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

from patchfm.model.windows import NORMS, PATCH, RESP

META_FILE = "patchfm.json"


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
    if norm == "fixed":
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


def forward(model: Chronos2Model, batch: dict) -> tuple[torch.Tensor | None, torch.Tensor]:
    """(loss over target rows, response quantiles [n, Q, H] in model input units).

    Chronos2Model averages its loss over every row, including the known-covariate rows that
    contribute zero, so we rescale it to a mean over target rows: per row, the mean over the
    horizon summed over quantile levels, as in Chronos-2.
    """
    out = model(**batch)
    loss = out.loss
    if loss is not None:
        is_target = torch.isnan(batch["future_covariates"][:, 0])
        loss = loss * is_target.numel() / is_target.sum()
    return loss, out.quantile_preds[RESP::2]
