"""Run plumbing for scripts/train.py: LR schedule, checkpoints that survive being killed,
graceful stopping, and a metrics history with progress plots for human checks."""

from __future__ import annotations

import json
import math
import shutil
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
import pandas as pd
import torch

from patchfm.model.chronos2 import META_FILE, save_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATE_FILE = "train_state.pt"


def lr_factor(cfg: dict):
    """Linear warmup, then cosine decay to min_lr_frac."""
    warm, total, floor = cfg["warmup_steps"], cfg["max_steps"], cfg["min_lr_frac"]

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


def param_groups(model, weight_decay: float) -> list[dict]:
    """No weight decay on norms, biases and token embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 and not name.startswith("shared") else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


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


def save_last(model, opt, sched, step: int, best: float, run_dir: Path, meta: dict, horizon: int) -> None:
    """Write last/ such that a complete checkpoint exists at every moment.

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
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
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


def load_train_state(ckpt: Path, opt, sched) -> dict:
    st = torch.load(ckpt / STATE_FILE, weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    if st.get("torch_rng") is not None:
        torch.set_rng_state(st["torch_rng"])
    if st.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    return st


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


def plot_progress(hist: pd.DataFrame, out: Path, title: str) -> None:
    """Training curves for a quick look: loss, val CRPS vs persistence, RMSE, spikes, coverage, LR."""
    if hist.empty:
        return
    tr, va = hist[hist.kind == "train"], hist[hist.kind == "val"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))

    def line(a, df, col, **kw):
        if col in df and df[col].notna().any():
            a.plot(df.step, df[col], **kw)

    a = ax[0, 0]
    if "loss" in tr:
        a.plot(tr.step, tr.loss, color="C0", alpha=0.3, lw=0.8)
        a.plot(tr.step, tr.loss.rolling(10, min_periods=1).mean(), color="C0", label="train")
    line(a, va, "loss", color="C3", marker="o", ms=3, label="val")
    a.set_yscale("log")
    a.set_title("loss (model units)")
    a = ax[0, 1]
    line(a, va, "cc_crps", color="C0", marker="o", ms=3, label="model")
    line(a, va, "cc_pers_crps", color="0.5", ls="--", label="persistence")
    a.set_yscale("log")
    a.set_title("val CRPS, CC/I0 (mV)")
    a = ax[0, 2]
    line(a, va, "cc_rmse_median", color="C0", marker="o", ms=3, label="median, all")
    line(a, va, "cc_rmse_subthreshold", color="C2", marker="o", ms=3, label="median, spikes masked")
    a.set_title("val RMSE (mV)")
    a = ax[1, 0]
    line(a, va, "cc_gamma", color="C0", marker="o", ms=3, label="coincidence factor")
    a.set_ylim(-0.1, 1)
    a.set_title("val spike timing (median forecast)")
    if "cc_spike_count_err" in va:
        b = a.twinx()
        b.plot(va.step, va.cc_spike_count_err, color="C1", marker="s", ms=3, label="|count error|")
        b.set_ylabel("spikes per window", color="C1")
    a = ax[1, 1]
    line(a, va, "cc_coverage_80", color="C0", marker="o", ms=3, label="10-90% band")
    a.axhline(0.8, color="0.5", ls="--", lw=0.8)
    a.set_ylim(0, 1)
    a.set_title("val coverage (nominal 0.8)")
    a = ax[1, 2]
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
