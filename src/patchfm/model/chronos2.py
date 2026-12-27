"""Chronos-2 (amazon/chronos-2, Apache-2.0) as the stim->response backbone.

We drive Chronos2Model.forward directly with batches from patchfm.model.windows, so we
don't need Chronos2Pipeline, which expects in-memory series. Saved checkpoints are
ordinary Chronos-2 directories (save_pretrained) plus patchfm.json, which records the
input normalization and the data they were trained on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from chronos.chronos2.model import Chronos2Model
from chronos.chronos_bolt import InstanceNorm

from patchfm.model.cell_embedder import load_cell_embedder, load_cell_reader, save_cell_embedder, save_cell_reader
from patchfm.model.spike_emd import SpikeEMD
from patchfm.model.sample_head import diff_energy_score, energy_score, load_sample_head, save_sample_head
from patchfm.model.spike_head import load_spike_head, save_spike_head
from patchfm.model.windows import NORMS, PATCH, PRENORMALIZED

META_FILE = "patchfm.json"
LOSS_SPACES = ("arcsinh", "linear")


class FixedNorm(InstanceNorm):
    """Chronos-2 scaling with loc 0 and scale 1, for inputs already normalized with fixed
    per-clamp-mode stats (windows.prepare). Keeps the arcsinh the model was pretrained with."""

    def forward(self, x, loc_scale=None):
        if loc_scale is None:
            ones = torch.ones((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)
            loc_scale = (torch.zeros_like(ones), ones)
        return super().forward(x, loc_scale)


def _run_in_fp32(module: torch.nn.Module) -> None:
    """Run a module in float32 even under bf16 autocast.

    bf16 keeps ~3 significant digits. In the patch embedding and quantile output layers that
    showed up as 0.3-1 mV steps in forecasts of quiet traces: the median's p99 error vs fp32
    was 0.34 mV, and 0.07 mV with these layers in fp32. They are a small share of the compute. Patches the instance's forward, so state_dict
    keys are unchanged.
    """
    inner = module.forward

    def forward(x):
        with torch.autocast(x.device.type, enabled=False):
            return inner(x.float())
    module.forward = forward


def load_model(name_or_path, norm: str | None = None, device="cuda") -> tuple[Chronos2Model, dict]:
    """HF hub id or saved checkpoint -> (model, meta). norm defaults to the checkpoint's, else 'instance'."""
    meta_path = Path(name_or_path) / META_FILE
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"base_model": str(name_or_path)}
    norm = norm or meta.get("norm", "instance")
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    model = Chronos2Model.from_pretrained(name_or_path, attn_implementation="sdpa")
    if norm in PRENORMALIZED:
        model.instance_norm = FixedNorm(use_arcsinh=model.chronos_config.use_arcsinh)
    _run_in_fp32(model.input_patch_embedding)
    _run_in_fp32(model.output_patch_embedding)
    model = model.to(device)
    if Path(name_or_path).is_dir():
        load_cell_embedder(model, Path(name_or_path))
        load_cell_reader(model, Path(name_or_path))
        load_spike_head(model, Path(name_or_path))
        load_sample_head(model, Path(name_or_path))
    meta["norm"] = norm
    return model, meta


def save_model(model: Chronos2Model, path: Path, meta: dict, horizon: int) -> None:
    """save_pretrained + patchfm.json; records the longer horizon trained on, as Chronos2Pipeline.fit does."""
    cc = model.chronos_config
    cc.max_output_patches = max(cc.max_output_patches, -(-horizon // PATCH))
    model.config.chronos_config = dict(cc.__dict__)
    path.mkdir(parents=True, exist_ok=True)
    extras = [name for name in ("cell_embedder", "cell_reader", "spike_head", "sample_head") if hasattr(model, name)]
    if extras:   # saved on their own; Chronos2Model.from_pretrained doesn't know them
        model.save_pretrained(path, state_dict={k: v for k, v in model.state_dict().items()
                                                if k.split(".")[0] not in extras})
    else:
        model.save_pretrained(path)
    if "cell_embedder" in extras:
        save_cell_embedder(model, path)
    if "cell_reader" in extras:
        save_cell_reader(model, path)
    if "spike_head" in extras:
        save_spike_head(model, path)
    if "sample_head" in extras:
        save_sample_head(model, path)
    (path / META_FILE).write_text(json.dumps(meta, indent=1, default=str))


def quantile_levels(model: Chronos2Model) -> np.ndarray:
    return np.asarray(model.chronos_config.quantiles, dtype=np.float32)


def to_device(batch: dict, device) -> dict:
    """Model kwargs on device (drops bookkeeping keys such as 'rows')."""
    keys = ("context", "group_ids", "future_covariates", "future_target", "embed_support", "spike_train",
            "resp_loc_scale")
    out = {k: torch.as_tensor(batch[k]).to(device, non_blocking=True) for k in keys if k in batch}
    out["num_output_patches"] = int(batch["num_output_patches"])
    return out


def quantile_loss(q_preds: torch.Tensor, target: torch.Tensor, quantiles: torch.Tensor) -> torch.Tensor:
    """Chronos-2's quantile loss: per row, 2x pinball averaged over the horizon and summed over
    quantile levels; mean over rows. q_preds [n, Q, H], target [n, H]; NaN targets are masked."""
    mask = torch.isfinite(target)[:, None]
    target = torch.where(mask, target[:, None], 0.0)
    q = quantiles.to(q_preds)[None, :, None]
    pinball = 2 * torch.abs((target - q_preds) * ((target <= q_preds).to(q_preds) - q))
    return (pinball * mask).mean(dim=-1).sum(dim=-1).mean()


def forward(model: Chronos2Model, batch: dict, loss_space: str = "arcsinh", spike_emd: SpikeEMD | None = None,
            parts: dict | None = None, out: dict | None = None
            ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """(loss over target rows, response quantiles [n, Q, H] in model input units, spike rate [n, H] or None).

    Target rows are the ones whose future covariates are NaN (windows.chronos2_batch): one response
    per group, however many support rows the group has.

    loss_space "arcsinh" is Chronos2Model's own loss, which it computes after its arcsinh. It
    averages over every row, including the known-covariate rows that contribute zero, so we
    rescale it to a mean over target rows. "linear" is the same loss on the forecasts in model
    input units, i.e. after the inverse arcsinh. With norm "fixed" that is mV / std, so the loss
    is proportional to the CRPS we report, and spikes aren't compressed: with the CC stats,
    arcsinh's slope is 0.2 at a +30 mV peak and 0.9 at -70 mV.

    A model with a spike head (patchfm.model.spike_head) also forecasts a spike rate, in expected spikes per
    sample. Its loss against batch["spike_train"] (windows.spike_trains; van Rossum, or the count-keeping earth
    mover's distance: the head's loss_kind), times the head's loss_weight and averaged over the rows that have a
    train (CC/I0), is added to the loss.

    spike_emd (patchfm.model.spike_emd), with a weight > 0, adds a spike-timing loss on the median forecast: the
    earth mover's distance (spike-ms) between its soft spikes and the recording's, over the CC/I0 windows.
    Soft spikes are defined in mV, so the batch needs "resp_loc_scale" (windows.response_loc_scale).

    A model with a sample head (patchfm.model.sample_head) also draws sample trajectories [n, m, H] (model units)
    around the median, put in out["samples"] if out is given. A flow head (kind "flow") draws them only then, and adds
    its flow-matching loss times its weight; for an energy head (kind "energy"), their energy score against the target, times the head's
    weight, is added to the loss, and with its diff_weight that of their differences at its diff_lags; with its
    spike_weight, also the energy score of their soft spike trains
    after van Rossum's filter (CC/I0 windows; needs "resp_loc_scale", as spike_emd does).

    parts, if given, gets the loss's terms (detached): quantile, and spike_head / emd (the spike EMD on the median) /
    count (its spike count error, logged only) / energy / energy_diff / energy_spike / flow where they apply.
    """
    if loss_space not in LOSS_SPACES:
        raise ValueError(f"loss_space must be one of {LOSS_SPACES}, got {loss_space!r}")
    target = batch.get("future_target")
    support = batch.get("embed_support")
    is_target = torch.isnan(batch["future_covariates"][:, 0])
    spikes = batch.get("spike_train")
    loc_scale = batch.get("resp_loc_scale")
    drop = {"embed_support", "spike_train", "resp_loc_scale"} | ({"future_target"} if loss_space == "linear" else set())   # linear: skip its own loss
    context = batch["context"][is_target]
    batch = {k: v for k, v in batch.items() if k not in drop}
    has_embedder, reader = hasattr(model, "cell_embedder"), getattr(model, "cell_reader", None)
    if has_embedder != (support is not None):
        raise ValueError("a model with a cell embedder needs the batch's embed_support, and only such a model takes it")
    if has_embedder:   # the cell vector goes onto every input token of the target response rows
        cell = model.cell_embedder(support)
        bias = torch.zeros(len(is_target), cell.shape[-1], device=cell.device, dtype=cell.dtype)
        bias[is_target] = cell
        model.encoder.row_bias = bias
    if reader is not None:   # the forecast tokens look up the support sweeps, with the stimulus at their own time
        if support is None:
            raise ValueError("a model with a cell reader needs the batch's embed_support")
        stim = batch["future_covariates"][torch.nonzero(is_target).squeeze(-1) - 1]     # its row comes just before
        reader.pending = (support, stim, is_target)
    try:
        res = model(**batch)
    finally:
        if reader is not None:
            reader.pending = None
        if has_embedder:
            model.encoder.row_bias = None
    q = res.quantile_preds[is_target]
    head, rate = getattr(model, "spike_head", None), None
    if head is not None:
        tokens, head.tokens = head.tokens, None
        rate = head(tokens[is_target])[:, :q.shape[-1]]
    sampler, samples = getattr(model, "sample_head", None), None
    i_med = int(torch.argmin((model.quantiles.to(q) - 0.5).abs()))
    if sampler is not None:
        tokens, sampler.tokens = sampler.tokens, None
        s_tokens, s_median = tokens[is_target], q[:, i_med].detach()
        if sampler.kind == "energy" or out is not None:   # a flow head samples only when asked (evaluation)
            samples = sampler(s_tokens, s_median)
        if out is not None:
            out["samples"] = samples
    if target is None:
        return None, q, rate
    if loss_space == "linear":
        loss = quantile_loss(q, target[is_target], model.quantiles)
    else:
        loss = res.loss * is_target.numel() / is_target.sum()
    if parts is not None:
        parts["quantile"] = loss.detach()
    if head is not None and head.loss_weight:
        if spikes is None:
            raise ValueError("a model with a spike head needs the batch's spike_train for its loss")
        has = torch.isfinite(spikes).all(-1)
        if has.any():
            head_loss = head.loss(rate[has], spikes[has]).mean()
            loss = loss + head.loss_weight * head_loss
            if parts is not None:
                parts["spike_head"] = head_loss.detach()
    if spike_emd is not None and spike_emd.weight:
        if loc_scale is None:
            raise ValueError("the spike_emd loss needs the batch's resp_loc_scale")
        loc, scale = loc_scale[:, :1], loc_scale[:, 1:]
        true = target[is_target]
        med = q[:, i_med]
        v0 = context[:, -1:]
        cc = (torch.isfinite(loc_scale).all(-1) & torch.isfinite(true).all(-1) & torch.isfinite(v0[:, 0]))
        if cc.any():
            e, c = spike_emd.terms(med[cc] * scale[cc] + loc[cc], true[cc] * scale[cc] + loc[cc],
                                   (v0[cc] * scale[cc] + loc[cc])[:, 0])
            loss = loss + spike_emd.loss(e, c)
            if parts is not None:
                parts["emd"], parts["count"] = e.mean().detach(), c.mean().detach()
    if sampler is not None and sampler.weight and sampler.kind == "flow":
        fm = sampler.loss(s_tokens, s_median, target[is_target])
        loss = loss + sampler.weight * fm
        if parts is not None:
            parts["flow"] = fm.detach()
    elif sampler is not None and sampler.weight:
        true = target[is_target]
        es = energy_score(samples, true).mean()
        loss = loss + sampler.weight * es
        if parts is not None:
            parts["energy"] = es.detach()
        if sampler.diff_weight and sampler.diff_lags:
            es_d = diff_energy_score(samples, true, sampler.diff_lags).mean()
            loss = loss + sampler.diff_weight * es_d
            if parts is not None:
                parts["energy_diff"] = es_d.detach()
        if sampler.spike_weight:
            if loc_scale is None:
                raise ValueError("the sample head's spike term needs the batch's resp_loc_scale")
            loc, scale = loc_scale[:, :1], loc_scale[:, 1:]
            v0 = context[:, -1:]
            cc = (torch.isfinite(loc_scale).all(-1) & torch.isfinite(true).all(-1) & torch.isfinite(v0[:, 0]))
            if cc.any():
                lc, sc = loc[cc], scale[cc]
                v0_mV = (v0[cc] * sc + lc)[:, 0]
                xs = sampler.spike_trace(samples[cc] * sc[:, None] + lc[:, None], v0_mV[:, None].expand(-1, samples.shape[1]))
                ys = sampler.spike_trace(true[cc] * sc + lc, v0_mV).detach()
                es_spk = energy_score(xs, ys).mean()
                loss = loss + sampler.spike_weight * es_spk
                if parts is not None:
                    parts["energy_spike"] = es_spk.detach()
    return loss, q, rate
