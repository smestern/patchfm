"""Run plumbing for scripts/train.py: LR schedule, checkpoints that survive being killed,
graceful stopping, and a metrics history with progress plots for human checks."""

from __future__ import annotations

import json
import math
import re
import shutil
import signal
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import pandas as pd
import torch
import yaml

from patchfm.model.chronos2 import META_FILE, save_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATE_FILE = "train_state.pt"


class _ConfigLoader(yaml.SafeLoader):
    pass


# PyYAML follows YAML 1.1, where a float needs a dot: 1.0e-5 loads as a float but 1e-5 as a string.
_ConfigLoader.add_implicit_resolver("tag:yaml.org,2002:float",
                                    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
                                    list("-+0123456789"))


def load_yaml(text: str):
    """yaml.safe_load, except that 1e-5 is a float (so `--set lr=1e-5` works)."""
    return yaml.load(text, Loader=_ConfigLoader)


def lr_factor(cfg: dict):
    """Linear warmup, then cosine decay to min_lr_frac."""
    warm, total, floor = cfg["warmup_steps"], cfg["max_steps"], cfg["min_lr_frac"]

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def param_groups(model, weight_decay: float, lr: float | None = None, embedder_lr_mult: float = 1.0,
                 sample_lr: float | None = None, reader_lr: float | None = None) -> list[dict]:
    """No weight decay on norms, biases and token embeddings. A cell embedder and a spike head (trained from
    scratch, unlike the pretrained backbone) get their own groups at lr * embedder_lr_mult; a sample head its own
    at sample_lr (default the same), so a head learning from zero can run faster than a backbone kept near its
    fine-tuned weights, and a cell reader its own at reader_lr (default sample_lr's)."""
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            kind = (3 if name.startswith("cell_reader.") else 2 if name.startswith("sample_head.")
                    else int(name.startswith(("cell_embedder.", "spike_head."))))
            groups.setdefault((kind, p.ndim >= 2 and not name.startswith("shared")), []).append(p)
    out = []   # backbone decay / no decay first, then the heads, so saved optimizer states still line up
    for kind, decays in ((0, True), (0, False), (1, True), (1, False), (2, True), (2, False), (3, True), (3, False)):
        params = groups.get((kind, decays))
        if not params:
            continue
        g = {"params": params, "weight_decay": weight_decay if decays else 0.0}
        if kind and lr is not None:
            g["lr"] = lr * embedder_lr_mult
        if kind >= 2 and sample_lr is not None:
            g["lr"] = sample_lr
        if kind == 3 and reader_lr is not None:
            g["lr"] = reader_lr
        out.append(g)
    return out


def freeze_backbone(model) -> None:
    """Train the sample head alone, or, with a cell reader, everything after the encoder (reader, quantile head, spike and
    sample heads), whose input the reader changes. Nothing else gets gradients, and the model goes into eval mode, so the
    heads learn from the tokens and medians they will see when sampling. With lr 0 instead (c2_flow_v3), the backbone's gradients were
    still computed and its dropout (0.1) stayed on. The caller must not call model.train() afterwards."""
    if not hasattr(model, "sample_head"):
        raise ValueError("freeze_backbone needs a model with a sample head")
    train = ("sample_head.",)
    if hasattr(model, "cell_reader"):
        train += ("cell_reader.", "output_patch_embedding.", "spike_head.")
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(train))
    model.eval()


class EMA:
    """Exponential moving average of the trainable weights, for val evals and the saved models.

    At a constant LR, val CRPS of single checkpoints moved by +/-10% from one eval to the next
    (c2_ft_v3, steps 1000-2500). The average over the last ~1/(1 - decay) steps is steadier.
    After n updates the decay is min(decay, (1 + n) / (10 + n)), so early on the average covers
    about the last n/10 steps and doesn't hold on to the starting weights (zero-shot ones in a
    fresh run: 0.999 alone would still give them 37% weight after 1000 steps).
    """

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay, self.updates = decay, 0
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.shadow = [p.detach().clone() for _, p in named]

    @staticmethod
    def _params(model) -> list[torch.Tensor]:
        return [p for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self, model) -> None:
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(self.shadow, self._params(model), 1.0 - decay)
        self.updates += 1

    @contextmanager
    def applied(self, model):
        """Inside the block the model has the averaged weights; its own come back afterwards."""
        params = self._params(model)
        with torch.no_grad():
            backup = [p.detach().clone() for p in params]
            for p, s in zip(params, self.shadow):
                p.copy_(s)
        try:
            yield model
        finally:
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates,
                "shadow": {n: s.cpu() for n, s in zip(self.names, self.shadow)}}

    def load_state_dict(self, st: dict) -> None:
        """Loads the averaged weights; the decay stays this EMA's (the config's)."""
        if set(st["shadow"]) != set(self.names):
            raise ValueError("saved EMA weights don't match the model's parameters")
        self.updates = st.get("updates", 0)
        with torch.no_grad():   # by name: a part attached to a loaded model comes last, but not once it is loaded itself
            for s, n in zip(self.shadow, self.names):
                s.copy_(st["shadow"][n])


# ---------------------------------------------------------------- checkpoints

def _retry(fn, tries: int = 5):
    """Windows: a virus scanner or indexer can briefly hold files that were just written."""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(1 + i)


def save_last(model, opt, sched, step: int, best: float, run_dir: Path, meta: dict, horizon: int,
              ema: EMA | None = None) -> None:
    """Write last/ such that a complete checkpoint exists at every moment.

    last/ holds the raw weights, for resuming; the EMA weights go in train_state.pt.
    The new checkpoint goes to last.tmp/. train_state.pt is written last, so its presence
    marks the checkpoint complete. Then last/ -> last.old/, last.tmp/ -> last/, and
    last.old/ is deleted. find_last recovers from a kill at any point in between.
    """
    tmp, last, old = run_dir / "last.tmp", run_dir / "last", run_dir / "last.old"
    if tmp.exists():
        _retry(lambda: shutil.rmtree(tmp))
    save_model(model, tmp, {**meta, "step": step}, horizon)
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                "best_val_loss": best, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                **({"ema": ema.state_dict()} if ema else {})},
               tmp / STATE_FILE)
    if old.exists():
        _retry(lambda: shutil.rmtree(old))
    if last.exists():
        _retry(lambda: last.rename(old))
    _retry(lambda: tmp.rename(last))
    if old.exists():
        _retry(lambda: shutil.rmtree(old))


def find_last(run_dir: Path) -> Path | None:
    """The complete checkpoint (last/, last.tmp/ or last.old/) with the highest step, if any."""
    best, best_step = None, -1
    for name in ("last", "last.tmp", "last.old"):
        d = run_dir / name
        if (d / STATE_FILE).exists() and (d / META_FILE).exists():
            step = json.loads((d / META_FILE).read_text()).get("step", 0)
            if step > best_step:
                best, best_step = d, step
    return best


def load_train_state(ckpt: Path, opt, sched, ema: EMA | None = None) -> dict:
    """Restores optimizer, scheduler, RNG and, if both sides have one, the EMA; returns the saved state."""
    st = torch.load(ckpt / STATE_FILE, weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    if ema is not None and "ema" in st:
        ema.load_state_dict(st["ema"])
    if st.get("torch_rng") is not None:
        torch.set_rng_state(st["torch_rng"])
    if st.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    return st


def shard_changes(run_info: dict, norm_stats: dict | None, manifest: dict) -> list[str]:
    """How the shards differ from the build a run started on; empty if they are the same build.

    run_info is the run's run.json; norm_stats are the stats its checkpoint was trained with.
    Runs from before these were recorded are compared on the build time alone.
    """
    out = []
    if run_info.get("shards_created") != manifest["created"]:
        out.append(f"rebuilt at {manifest['created']}; the run started on the {run_info.get('shards_created')} build")
    old_ids = run_info.get("shards_dandisets")
    new_ids = sorted(d["id"] for d in manifest["dandisets"])
    if old_ids is not None and sorted(old_ids) != new_ids:
        out.append(f"dandisets {sorted(old_ids)} -> {new_ids}")
    for mode, chans in (manifest["norm_stats"].items() if norm_stats else ()):
        for ch, new in chans.items():
            old = norm_stats.get(mode, {}).get(ch)
            if old is None:
                out.append(f"{mode} {ch}: new norm stats (mean {new['mean']:.4g}, std {new['std']:.4g})")
            elif old != new:
                out.append(f"{mode} {ch} norm: mean {old['mean']:.4g} -> {new['mean']:.4g}, "
                           f"std {old['std']:.4g} -> {new['std']:.4g}")
    return out


# ---------------------------------------------------------------- stopping

def deadline(stop_at: str | None = None, max_hours: float | None = None, now: datetime | None = None) -> datetime | None:
    """Earliest of the next HH:MM wall-clock time and now + max_hours."""
    now = now or datetime.now()
    out = []
    if max_hours:
        out.append(now + timedelta(hours=max_hours))
    if stop_at:
        h, m = (int(x) for x in stop_at.split(":"))
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        out.append(t if t > now else t + timedelta(days=1))
    return min(out) if out else None


class Stopper:
    """Requests a graceful stop (save last/, then exit) on Ctrl+C, Ctrl+Break or console close,
    a file named STOP in the run dir, or a deadline. A second Ctrl+C exits without saving.

    Closing the console window gives Windows ~5 s before it kills the process, which may not
    be enough to save, so the periodic saves bound what is lost.
    """

    def __init__(self, run_dir: Path, until: datetime | None = None, install_signals: bool = True):
        self.file, self.until, self.reason = run_dir / "STOP", until, None
        if self.file.exists():
            self.file.unlink()     # left over from the last session
        if install_signals:
            signal.signal(signal.SIGINT, self._on_signal)
            if hasattr(signal, "SIGBREAK"):
                signal.signal(signal.SIGBREAK, self._on_signal)

    def _on_signal(self, signum, frame):
        if self.reason:
            raise KeyboardInterrupt
        self.reason = signal.Signals(signum).name
        print(f"\n{self.reason}: saving after this step and exiting (press Ctrl+C again to quit without saving)",
              flush=True)

    def check(self) -> str | None:
        if self.reason is None and self.file.exists():
            self.file.unlink()
            self.reason = "STOP file"
        if self.reason is None and self.until and datetime.now() >= self.until:
            self.reason = f"time limit ({self.until:%Y-%m-%d %H:%M})"
        return self.reason


# ---------------------------------------------------------------- history and plots

class History:
    """Train/val metrics by step in history.csv. On resume, rows after the checkpoint's step are
    dropped, because that stretch of training is redone."""

    def __init__(self, path: Path, resume_step: int = 0):
        self.path = path
        self.rows: list[dict] = []
        if path.exists():
            df = pd.read_csv(path)
            self.rows = df[df.step <= resume_step].to_dict("records")
            self._write()

    def add(self, kind: str, step: int, **values) -> None:
        self.rows.append({"kind": kind, "step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **values})
        self._write()

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def _write(self) -> None:
        pd.DataFrame(self.rows).to_csv(self.path, index=False)


def plot_progress(hist: pd.DataFrame, out: Path, title: str, grad_clip: float | None = None) -> None:
    """Training curves for a quick look: loss, val CRPS vs persistence, RMSE, grad norm, spikes over
    the whole horizon and its first 20 ms, coverage, LR."""
    if hist.empty:
        return
    tr, va = hist[hist.kind == "train"], hist[hist.kind == "val"]
    fig, ax = plt.subplots(2, 4, figsize=(20, 7.5))

    def line(a, df, col, **kw):
        if col in df and df[col].notna().any():
            a.plot(df.step, df[col], **kw)

    a = ax[0, 0]
    if "loss" in tr:
        a.plot(tr.step, tr.loss, color="C0", alpha=0.3, lw=0.8)
        a.plot(tr.step, tr.loss.rolling(10, min_periods=1).mean(), color="C0", label="train")
    line(a, va, "loss", color="C3", marker="o", ms=3, label="val")
    line(a, va, "raw_loss", color="C3", ls=":", lw=0.8, label="val, raw weights (no EMA)")
    a.set_yscale("log")
    a.set_title("loss (model units)")
    a = ax[0, 1]
    line(a, va, "cc_crps", color="C0", marker="o", ms=3, label="model")
    line(a, va, "raw_cc_crps", color="C0", ls=":", lw=0.8, label="raw weights (no EMA)")
    line(a, va, "cc_s_crps", color="C2", marker="^", ms=3, label="sample head (8 samples)")
    line(a, va, "cc_pers_crps", color="0.5", ls="--", label="persistence")
    a.set_yscale("log")
    a.set_title("val CRPS, CC/I0 (mV)")
    a = ax[0, 2]
    line(a, va, "cc_rmse_median", color="C0", marker="o", ms=3, label="median, all")
    line(a, va, "cc_rmse_subthreshold", color="C2", marker="o", ms=3, label="median, spikes masked")
    line(a, va, "cc_s_rmse_subthreshold", color="C2", ls="--", marker="^", ms=3, label="one sample, spikes masked")
    a.set_title("val RMSE (mV)")
    a = ax[0, 3]
    if "grad_norm" in tr:
        a.plot(tr.step, tr.grad_norm, color="C0", lw=0.8, label="before clipping")
    if grad_clip:
        a.axhline(grad_clip, color="C3", ls="--", lw=0.8, label="clip")
    a.set_yscale("log")
    a.set_title("grad norm")
    a = ax[1, 0]
    line(a, va, "cc_gamma", color="C0", marker="o", ms=3, label="coincidence factor")
    line(a, va, "cc_vr", color="C2", marker="D", ms=3, label="van Rossum / no-spike forecast (lower is better)")
    line(a, va, "cc_rate_vr", color="C3", marker="D", ms=3, label="spike head: van Rossum / no-spike")
    line(a, va, "cc_emd", color="C4", marker="^", ms=3, label="earth mover's / no-spike (timing only)")
    line(a, va, "cc_rate_kemd", color="C5", marker="v", ms=3, label="spike head: earth mover's (counts kept) / no-spike")
    line(a, va, "cc_s_gamma", color="C0", ls="--", marker="^", ms=3, label="one sample: coincidence factor")
    line(a, va, "cc_s_vr", color="C2", ls="--", marker="^", ms=3, label="one sample: van Rossum / no-spike")
    a.set_ylim(-0.1, 1.2)
    a.set_title("val spike timing, whole horizon (median)")
    if "cc_spike_count_err" in va:
        b = a.twinx()
        b.plot(va.step, va.cc_spike_count_err, color="C1", marker="s", ms=3, label="|count error|")
        b.set_ylabel("|count error|, spikes per window", color="C1")
    a = ax[1, 1]
    line(a, va, "cc_gamma_early", color="C0", marker="o", ms=3, label="coincidence factor")
    line(a, va, "cc_vr_early", color="C2", marker="D", ms=3, label="van Rossum / no-spike forecast (lower is better)")
    line(a, va, "cc_rate_vr_early", color="C3", marker="D", ms=3, label="spike head: van Rossum / no-spike")
    line(a, va, "cc_emd_early", color="C4", marker="^", ms=3, label="earth mover's / no-spike (timing only)")
    line(a, va, "cc_rate_kemd_early", color="C5", marker="v", ms=3,
         label="spike head: earth mover's (counts kept) / no-spike")
    line(a, va, "cc_s_gamma_early", color="C0", ls="--", marker="^", ms=3, label="one sample: coincidence factor")
    line(a, va, "cc_s_vr_early", color="C2", ls="--", marker="^", ms=3, label="one sample: van Rossum / no-spike")
    a.set_ylim(-0.1, 1.2)
    a.set_title("val spikes, first 20 ms (median)")
    if "cc_peak_err_early" in va and va.cc_peak_err_early.notna().any():
        b = a.twinx()
        b.plot(va.step, va.cc_peak_err_early, color="C1", marker="s", ms=3)
        b.axhline(0, color="C1", ls=":", lw=0.8)
        b.set_ylabel("spike peak undershoot (mV)", color="C1")
    a = ax[1, 2]
    line(a, va, "cc_coverage_80", color="C0", marker="o", ms=3, label="inside 10-90% band")
    line(a, va, "cc_below_q10", color="C3", marker="v", ms=3, label="below 10% quantile")
    line(a, va, "cc_above_q90", color="C2", marker="^", ms=3, label="above 90% quantile")
    for y in (0.8, 0.1):
        a.axhline(y, color="0.5", ls="--", lw=0.8)
    a.set_ylim(0, 1)
    a.set_title("val coverage (nominal 0.8, misses 0.1 per side)")
    a = ax[1, 3]
    line(a, tr, "lr", color="C0", label="lr")
    a.set_yscale("log")
    a.set_title("learning rate / throughput")
    if "windows_per_s" in tr:
        b = a.twinx()
        b.plot(tr.step, tr.windows_per_s, color="C1", alpha=0.6, lw=0.8)
        b.set_ylabel("windows/s", color="C1")
    for a in ax.flat:
        a.set_xlabel("step")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7, loc="best")
    last = hist.step.max()
    fig.suptitle(f"{title}: step {last}, updated {time.strftime('%Y-%m-%d %H:%M')}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
