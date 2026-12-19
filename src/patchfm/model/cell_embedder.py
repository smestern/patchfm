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

One vector, the same at every time step and averaged over the sweeps, can say where a cell rests but not "at about
this current, it goes into depolarization block": c2_flow_v4 forecast 63 such steps from rest with 16 spikes instead
of 2.7, and did as well with another cell's sweeps. CellReader is the other half. It keeps the support sweeps as
sequences of tokens (2.6 ms each) and lets every forecast token look up the ones it needs by cross-attention, with the
stimulus at its own time in the query. It works on Chronos-2's output tokens, before the quantile head and the heads
that share its input, so the forecast tokens already know the target's own past and stimulus, and it can be trained
without the backbone. Its last layer starts at zero too.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

EMBEDDER_FILE = "cell_embedder.pt"
READER_FILE = "cell_reader.pt"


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


def _sin_positions(n: int, width: int, device) -> torch.Tensor:
    t = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    f = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10_000.0) / width))
    return torch.cat([torch.sin(t * f), torch.cos(t * f)], dim=-1)[:, :width]


class CellReader(nn.Module):
    def __init__(self, d_model: int, patch: int, width: int = 256, layers: int = 2, support_layers: int = 2,
                 heads: int = 4):
        super().__init__()
        self.config = {"d_model": d_model, "patch": patch, "width": width, "layers": layers,
                       "support_layers": support_layers, "heads": heads}
        self.net = nn.Sequential(                                   # 64 samples (2.6 ms) per token
            nn.Conv1d(2, 64, 16, stride=8, padding=4), nn.GELU(),
            nn.Conv1d(64, 128, 8, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(128, width, 4, stride=2, padding=1),
        )
        kw = dict(dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encode = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, **kw), support_layers,
                                            norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.inp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, width))
        self.inp_stim = nn.Linear(patch, width)
        self.read = nn.TransformerDecoder(nn.TransformerDecoderLayer(width, heads, 4 * width, **kw), layers,
                                          norm=nn.LayerNorm(width))
        self.out = nn.Linear(width, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.patch = patch
        self.pending = None                                         # (support, stimulus, target rows), set by forward()

    def forward(self, tokens: torch.Tensor, support: torch.Tensor, stim: torch.Tensor) -> torch.Tensor:
        """tokens [n, P, d_model] of the target rows, support [n, K, L, 2] and the horizon's stimulus [n, H] in model
        input units -> what to add to the tokens [n, P, d_model]."""
        with torch.autocast(tokens.device.type, enabled=False):
            n, k, length, _ = support.shape
            p, width = tokens.shape[1], self.config["width"]
            s = self.net(torch.arcsinh(support.float().reshape(n * k, length, 2).transpose(1, 2))).transpose(1, 2)
            s = self.encode(s + _sin_positions(s.shape[1], width, s.device)).reshape(n, -1, width)
            stim = nn.functional.pad(torch.arcsinh(stim.float()), (0, p * self.patch - stim.shape[-1]))
            x = self.inp(tokens.float()) + self.inp_stim(stim.reshape(n, p, self.patch))
            return self.out(self.read(x + _sin_positions(p, width, x.device), s))


def _read_cells(reader: CellReader):
    def hook(module, args):
        if reader.pending is None:
            return None
        support, stim, is_target = reader.pending
        tokens = args[0].float()                                    # the quantile head runs in float32 (load_model)
        add = torch.zeros_like(tokens)
        add[is_target] = reader(tokens[is_target], support, stim)
        return (tokens + add, *args[1:])
    return hook


def attach_cell_reader(model, config: dict | None = None, **kw) -> CellReader:
    """Give a Chronos2Model a cell_reader submodule and a pre-hook on its quantile head that adds the reader's output to
    the target rows' forecast tokens. The spike and sample heads see the changed tokens, whatever the order the heads
    were attached in: they take the quantile head's input from forward hooks, which run after every pre-hook."""
    if config is None:
        config = {"d_model": model.config.d_model, "patch": model.chronos_config.output_patch_size, **kw}
    reader = CellReader(**config).to(model.device)
    model.cell_reader = reader
    model.output_patch_embedding.register_forward_pre_hook(_read_cells(reader))
    return reader


def save_cell_reader(model, path: Path) -> None:
    torch.save({"config": model.cell_reader.config, "state_dict": model.cell_reader.state_dict()},
               Path(path) / READER_FILE)


def load_cell_reader(model, path: Path) -> bool:
    """Attach and load a saved reader if path has one."""
    f = Path(path) / READER_FILE
    if not f.exists():
        return False
    st = torch.load(f, map_location=model.device, weights_only=True)
    attach_cell_reader(model, st["config"]).load_state_dict(st["state_dict"])
    return True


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
