"""Cell context for the forecaster: a vector summarizing other sweeps of the same cell.

Each cell has its own passive properties (resting Vm, input resistance, time constant, sag,
threshold), which 164 ms of one sweep only hints at, so a model that can't tell cells apart
learns their average. CellEmbedder reads K windows (stimulus and response) from other sweeps of
the target's cell, encodes each with a small strided 1-D conv net, averages over the K, and maps
the result to a d_model vector. That vector is added to every input token of the target response
row, through a pre-hook on Chronos-2's encoder, so it is present at every time position.
(Chronos-2 mixes rows only at the same time position, so support sweeps given as extra rows reach
the target poorly; ab_support1.) It works for new cells, which only need a few recorded sweeps.

The last layer starts at zero, so a freshly attached embedder leaves the model's output unchanged.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

EMBEDDER_FILE = "cell_embedder.pt"


class CellEmbedder(nn.Module):
    def __init__(self, d_model: int, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(                                   # 8192 samples -> 32 positions
            nn.Conv1d(2, 64, 16, stride=8), nn.GELU(),
            nn.Conv1d(64, 128, 8, stride=4), nn.GELU(),
            nn.Conv1d(128, width, 8, stride=4), nn.GELU(),
            nn.Conv1d(width, width, 4, stride=2), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, d_model))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.config = {"d_model": d_model, "width": width}

    def forward(self, support: torch.Tensor) -> torch.Tensor:
        """support [n, K, L, 2] (stimulus, response) in model input units -> [n, d_model]."""
        n, k, length, _ = support.shape
        x = torch.arcsinh(support.reshape(n * k, length, 2).transpose(1, 2))   # same squashing as Chronos-2's input
        h = self.net(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
        return self.head(h.reshape(n, k, -1).mean(1))                          # average over the K sweeps


def _add_row_bias(module, args, kwargs):
    bias = getattr(module, "row_bias", None)
    if bias is not None:
        emb = kwargs["inputs_embeds"]
        kwargs["inputs_embeds"] = emb + bias[:, None, :].to(emb.dtype)
    return args, kwargs


def attach_cell_embedder(model, config: dict | None = None) -> CellEmbedder:
    """Give a Chronos2Model a cell_embedder submodule (so optimizer, EMA and grad clipping see it) and
    the encoder pre-hook that adds model.encoder.row_bias [rows, d_model] to its input tokens."""
    emb = CellEmbedder(**(config or {"d_model": model.config.d_model})).to(model.device)
    model.cell_embedder = emb
    model.encoder.row_bias = None
    model.encoder.register_forward_pre_hook(_add_row_bias, with_kwargs=True)
    return emb


def save_cell_embedder(model, path: Path) -> None:
    torch.save({"config": model.cell_embedder.config, "state_dict": model.cell_embedder.state_dict()},
               Path(path) / EMBEDDER_FILE)


def load_cell_embedder(model, path: Path) -> bool:
    """Attach and load a saved embedder if path has one."""
    f = Path(path) / EMBEDDER_FILE
    if not f.exists():
        return False
    st = torch.load(f, map_location=model.device, weights_only=True)
    attach_cell_embedder(model, st["config"]).load_state_dict(st["state_dict"])
    return True
