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

from patchfm.model.windows import NORMS, PATCH, PRENORMALIZED, RESP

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
    meta["norm"] = norm
    return model.to(device), meta


def save_model(model: Chronos2Model, path: Path, meta: dict, horizon: int) -> None:
    """save_pretrained + patchfm.json; records the longer horizon trained on, as Chronos2Pipeline.fit does."""
    cc = model.chronos_config
    cc.max_output_patches = max(cc.max_output_patches, -(-horizon // PATCH))
    model.config.chronos_config = dict(cc.__dict__)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    (path / META_FILE).write_text(json.dumps(meta, indent=1, default=str))


def quantile_levels(model: Chronos2Model) -> np.ndarray:
    return np.asarray(model.chronos_config.quantiles, dtype=np.float32)


def to_device(batch: dict, device) -> dict:
    """Model kwargs on device (drops bookkeeping keys such as 'rows')."""
    keys = ("context", "group_ids", "future_covariates", "future_target")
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


def forward(model: Chronos2Model, batch: dict, loss_space: str = "arcsinh") -> tuple[torch.Tensor | None, torch.Tensor]:
    """(loss over target rows, response quantiles [n, Q, H] in model input units).

    loss_space "arcsinh" is Chronos2Model's own loss, which it computes after its arcsinh. It
    averages over every row, including the known-covariate rows that contribute zero, so we
    rescale it to a mean over target rows. "linear" is the same loss on the forecasts in model
    input units, i.e. after the inverse arcsinh. With norm "fixed" that is mV / std, so the loss
    is proportional to the CRPS we report, and spikes aren't compressed: with the CC stats,
    arcsinh's slope is 0.2 at a +30 mV peak and 0.9 at -70 mV.
    """
    if loss_space not in LOSS_SPACES:
        raise ValueError(f"loss_space must be one of {LOSS_SPACES}, got {loss_space!r}")
    target = batch.get("future_target")
    if loss_space == "linear":
        batch = {k: v for k, v in batch.items() if k != "future_target"}   # skip the model's own loss
    out = model(**batch)
    q = out.quantile_preds[RESP::2]
    if target is None:
        return None, q
    if loss_space == "linear":
        return quantile_loss(q, target[RESP::2], model.quantiles), q
    is_target = torch.isnan(batch["future_covariates"][:, 0])
    return out.loss * is_target.numel() / is_target.sum(), q
