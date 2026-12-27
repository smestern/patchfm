"""Train the causal simulator (patchfm.model.causal) on whole-sweep windows: from scratch (configs/causal.yaml),
or continuing another run's weights with a new schedule (init_from; configs/causal_continue.yaml).

    uv run python scripts/train_causal.py                          # start configs/causal.yaml's run_name
    uv run python scripts/train_causal.py --config configs/causal_continue.yaml
    uv run python scripts/train_causal.py --resume F:\\runs\\cs_v1 --stop-at 08:00
    uv run python scripts/train_causal.py --set run_name=cs_smoke max_steps=200 eval_every=100

Stopping: Ctrl+C once (saves last/ after the step), a file named STOP in the run dir, or --stop-at/--max-hours.

Run dir ($PATCHFM_RUNS_ROOT/<run_name>):
  progress.png, history.csv, train.log   curves, every logged number, everything printed
  val/sim_step_NNNNNN.png                8 val sweeps from their start: recorded, 10-90% of sim_draws, 3 draws, median
  last/                                  model, optimizer and EMA for resuming
  best/, snapshots/step_NNNNNN/          EMA weights: lowest val loss, and every snapshot_every steps
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from patchfm import paths
from patchfm.data.shards import ShardStore, _git_commit
from patchfm.data.stimuli import KINDS, load_stimuli
from patchfm.model.causal import MODEL_FILE, CausalSim, n_params, save
from patchfm.model.sweeps import SweepBatches, fixed_batches
from patchfm.model.training import EMA, History, Stopper, deadline, load_yaml, lr_factor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATE_FILE = "train_state.pt"


def to_dev(b: dict, dev) -> dict:
    """Arrays (numpy, or the tensors a DataLoader makes of them) to the device; row numbers and starts stay as numpy."""
    out = {}
    for k, v in b.items():
        if k in ("rows", "starts", "support_rows"):
            out[k] = np.asarray(v)
        else:
            out[k] = (torch.from_numpy(v) if isinstance(v, np.ndarray) else v).to(dev, non_blocking=True)
    return out


def batch_loss(model, b, input_noise=0.0, parts=False, weighted=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.loss(b["stim"], b["volt"], b["support"], b["ref"], b["mask"], b["weight"] if weighted else None,
                          input_noise, parts)


@torch.no_grad()
def validate(model, val: list[dict], dev, groups: list[np.ndarray] | None = None) -> dict:
    """groups: per batch, a label per window (its dandiset): adds val_<label>, the mean over those windows."""
    model.eval()
    tot, spk, quiet, first, kl, per_w = [], [], [], [], [], []
    for b in val:
        b = to_dev(b, dev)
        torch.manual_seed(0)
        loss, per = batch_loss(model, b, parts=True, weighted=False)
        tot.append(model.stats.get("flow", float(loss)))      # with a sweep latent: the flow loss alone
        kl.append(model.stats.get("kl", float("nan")))
        spk.append(per[b["spiky"]].cpu())
        quiet.append(per[~b["spiky"]].cpu())
        first.append(per[:, :4][b["mask"][:, :4]].cpu())           # the first 5 ms: where it starts from
        per_w.append(per.float().nanmean(1).cpu().numpy())
    model.train()
    cat = lambda xs: float(torch.cat(xs).nanmean())
    out = {"val_loss": float(np.mean(tot)), "val_spike": cat(spk), "val_quiet": cat(quiet), "val_first": cat(first)}
    if groups is not None:
        w, g = np.concatenate(per_w), np.concatenate(groups)
        out.update({f"val_{k}": float(np.nanmean(w[g == k])) for k in sorted(set(g))})
    return out if np.isnan(kl).all() else {**out, "val_kl": float(np.mean(kl))}
    # val_loss is unweighted; val_spike: patches with a spike and their neighbours; val_quiet: the rest


def pick_sims(val: list[dict], store: ShardStore, kinds: np.ndarray, n: int) -> list[tuple[int, int]]:
    """n val windows that start where their sweep does, spread over stimulus kinds and dandisets: one of each kind
    (rarest first), then one per dandiset, then new (dandiset, kind) pairs, then the rest in order. Fixed for the
    run, so steps compare."""
    cands = [(j, i) for j, b in enumerate(val) for i in range(len(b["rows"])) if b["starts"][i] == 0]
    did = store.sweeps.dandiset_id.to_numpy()
    key = lambda c: (did[val[c[0]]["rows"][c[1]]], int(kinds[val[c[0]]["rows"][c[1]]]))
    counts = np.bincount([key(c)[1] for c in cands], minlength=len(KINDS))
    picks: list[tuple[int, int]] = []

    def take(new) -> None:
        for c in cands:
            if len(picks) < n and c not in picks and new(key(c), [key(q) for q in picks]):
                picks.append(c)

    for k in sorted({key(c)[1] for c in cands}, key=lambda k: counts[k]):
        take(lambda ck, got, k=k: ck[1] == k and k not in [g[1] for g in got])
    take(lambda ck, got: ck[0] not in [g[0] for g in got])
    take(lambda ck, got: ck not in got)
    take(lambda ck, got: True)
    return sorted(picks, key=key)


SAMPLE_COLORS = ("tab:green", "tab:purple", "tab:brown")


def draw_sims(model, val: list[dict], picks: list[tuple[int, int]], store: ShardStore, kinds: np.ndarray, draws: int,
              ms: float, history_noise: float, out: Path, title: str, dev) -> None:
    """Each pick simulated `draws` times from the sweep's start (nothing but the stimulus and the support): the
    recording, the 10-90% band and median of the draws, three of them, and their spike rate (upward crossings of
    -10 mV, per ms, in 2 ms bins); the stimulus below. Two rows of four, as the c2 runs drew them."""
    if not picks:
        return
    rate = store.rate_hz
    length = min(int(ms * rate / 1000) // model.patch * model.patch, val[0]["stim"].shape[1])
    take = lambda k: np.stack([val[j][k][i] for j, i in picks])
    rep = lambda x: torch.from_numpy(np.asarray(x)).to(dev).repeat_interleave(draws, 0)
    model.eval()
    sims = model.simulate(rep(take("stim")[:, :length]), rep(take("support")), rep(take("ref")),
                          generator=torch.Generator(device=dev).manual_seed(0), history_noise=history_noise)
    model.train()
    sims = sims.cpu().numpy().reshape(len(picks), draws, length)
    t = np.arange(length) / rate * 1000
    cols = 4
    rows = -(-len(picks) // cols)
    fig = plt.figure(figsize=(4.6 * cols, 4.8 * rows))
    gs = fig.add_gridspec(3 * rows, cols, height_ratios=[3, 1, 0.55] * rows, hspace=0.35, wspace=0.42)
    s = store.sweeps
    bins = np.arange(0, t[-1] + 2, 2.0)
    for k, (j, i) in enumerate(picks):
        r, c = divmod(k, cols)
        a = fig.add_subplot(gs[3 * r, c])
        u = fig.add_subplot(gs[3 * r + 1, c], sharex=a)
        row = val[j]["rows"][i]
        lo, med, hi = np.percentile(sims[k], [10, 50, 90], axis=0)
        rec = np.where(np.repeat(val[j]["mask"][i], model.patch)[:length], val[j]["volt"][i, :length], np.nan)
        a.plot(t, rec, color="k", lw=0.7, label="recorded", zorder=3)        # not past the sweep's end
        a.fill_between(t, lo, hi, color="tab:blue", alpha=0.3, lw=0, label="10-90%")
        for d, col in zip(range(min(3, draws)), SAMPLE_COLORS):
            a.plot(t, sims[k, d], color=col, lw=0.6, label="samples" if d == 0 else None)
        a.plot(t, med, color="tab:blue", lw=1.2, label="median")
        up = (sims[k][:, 1:] >= -10) & (sims[k][:, :-1] < -10)
        times = np.nonzero(up)[1] / rate * 1000
        a2 = a.twinx()
        a2.hist(times, bins=bins, weights=np.full(len(times), 1 / (draws * 2.0)), color="tab:red", alpha=0.35)
        a2.set_ylim(0, 0.5)
        a2.set_ylabel("spike rate (/ms)", color="tab:red", fontsize=8)
        a2.tick_params(labelsize=7)
        a.set_ylabel("mV")
        desc = s.at[row, "stimulus_description"]
        a.set_title(f"{s.at[row, 'dandiset_id']} {s.at[row, 'clamp_mode']} | {desc}\n"
                    f"cell {s.at[row, 'cell_idx']}, {KINDS[kinds[row]]}", fontsize=8)
        u.plot(t, val[j]["stim"][i, :length], color="tab:orange", lw=0.8)
        u.set_ylabel("pA")
        u.set_xlabel("ms from the sweep's start", fontsize=8)
        for x in (a, u):
            x.tick_params(labelsize=7)
        if k == 0:
            a.legend(loc="upper left", fontsize=6)
    fig.suptitle(title)
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)


def plot(hist, out: Path, title: str) -> None:
    if hist.empty:
        return
    tr, va = hist[hist.kind == "train"], hist[hist.kind == "val"]
    fig, ax = plt.subplots(1, 5, figsize=(25, 4))
    ax[0].plot(tr.step, tr.loss, lw=0.6, label="train")
    by_d = sorted(c for c in hist.columns if c.startswith("val_") and c[4:].isdigit())
    if len(va):
        ax[0].plot(va.step, va.val_loss, "o-", label="val (EMA)")
        for col in ("val_spike", "val_quiet", "val_first"):
            ax[1].plot(va.step, va[col], "o-", label=col)
        for col in by_d:
            ax[2].plot(va.step, va[col], "o-", ms=3, label=col[4:])
    for a in ax[:3]:
        a.set_yscale("log")
    ax[3].plot(tr.step, tr.grad_norm, lw=0.6)
    ax[3].set_yscale("log")
    ax[4].plot(tr.step, tr.lr)
    for a, t in zip(ax, ("loss (weighted)", "val loss by patch", "val loss by dandiset", "grad norm", "lr")):
        a.set_title(t)
        a.set_xlabel("step")
    ax[0].legend()
    ax[1].legend()
    if by_d:
        ax[2].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def save_last(model, ema, opt, sched, step, best, run_dir: Path) -> None:
    tmp = run_dir / "last.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    save(model, tmp, {"step": step})
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "ema": ema.state_dict(), "step": step,
                "best": best}, tmp / STATE_FILE)
    shutil.rmtree(run_dir / "last", ignore_errors=True)
    tmp.rename(run_dir / "last")


def save_ema(model, ema, path: Path, step: int) -> None:
    with ema.applied(model):
        save(model, path, {"step": step, "ema": True})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(paths.DEFAULT_TRAIN_CONFIG.parent / "causal.yaml"))
    p.add_argument("--resume", metavar="RUN_DIR")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    p.add_argument("--stop-at", metavar="HH:MM")
    p.add_argument("--max-hours", type=float)
    args = p.parse_args()
    overrides = {k: load_yaml(v) for k, v in (s.split("=", 1) for s in args.set)}
    cfg = {**load_yaml(Path(args.config).read_text()), **overrides}
    if args.resume:
        run_dir = Path(args.resume)
        cfg = {**load_yaml((run_dir / "config.yaml").read_text()), **overrides}
    else:
        run_dir = paths.runs_root() / cfg["run_name"]
        if run_dir.exists():
            p.error(f"{run_dir} exists; continue it with --resume")
    (run_dir / "val").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    dev = torch.device("cuda")
    if cfg.get("gpu_memory_fraction"):         # the allocator frees its cache at this share instead of growing past it
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_memory_fraction"], torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    shards = paths.shards_root() / cfg["shards"]
    model = CausalSim(**cfg["model"]).to(dev)
    decay = [q for n, q in model.named_parameters() if q.ndim >= 2]
    other = [q for n, q in model.named_parameters() if q.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": other, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    ema = EMA(model, cfg["ema_decay"])
    step, best = 0, math.inf
    if args.resume and (run_dir / "last" / MODEL_FILE).exists():
        st = torch.load(run_dir / "last" / MODEL_FILE, map_location=dev, weights_only=True)
        model.load_state_dict(st["state_dict"])
        tr = torch.load(run_dir / "last" / STATE_FILE, map_location=dev, weights_only=False)
        opt.load_state_dict(tr["opt"])
        sched.load_state_dict(tr["sched"])
        ema.load_state_dict(tr["ema"])
        step, best = tr["step"], tr["best"]
        log(f"resumed {run_dir} at step {step}")
    else:
        (run_dir / "run.json").write_text(json.dumps({"git_commit": _git_commit(), "started": time.strftime("%c"),
                                                      "params": n_params(model), "init_from": cfg.get("init_from")},
                                                     indent=1))
        log(f"new run {run_dir}: {n_params(model) / 1e6:.1f}M parameters")
        if cfg.get("init_from"):            # a branch: another run's weights (and EMA), a new optimizer and schedule
            src = Path(cfg["init_from"])
            if not src.is_absolute():       # e.g. cs_v3/last: under the runs root
                src = paths.runs_root() / src
            st = torch.load(src / MODEL_FILE, map_location=dev, weights_only=True)
            if st["config"] != model.config:
                raise ValueError(f"init_from {src} has model settings {st['config']}, not {model.config}")
            model.load_state_dict(st["state_dict"])
            ema = EMA(model, cfg["ema_decay"])
            if (src / STATE_FILE).exists():
                ema.load_state_dict(torch.load(src / STATE_FILE, map_location=dev, weights_only=False)["ema"])
            log(f"weights from {src} (step {st.get('step', '?')})")
    hist = History(run_dir / "history.csv", step)
    tokens, patch = model.config["context"], model.patch
    common = dict(tokens=tokens, patch=patch, support_sweeps=cfg["support_sweeps"], support_pick=cfg["support_pick"],
                  start_frac=cfg["start_frac"], state_weight=cfg["state_weight"])
    t0 = time.time()
    val = fixed_batches(shards, cfg["eval_windows"], cfg["batch_size"], seed=cfg["seed"], split="val", **common)
    store = ShardStore(shards)
    kinds = load_stimuli(store)["kind"].to_numpy()
    groups = [store.sweeps.dandiset_id.to_numpy()[b["rows"]] for b in val]
    picks = pick_sims(val, store, kinds, cfg.get("sim_sweeps", 8))
    log(f"{len(val) * cfg['batch_size']} val windows in {time.time() - t0:.0f} s: "
        + ", ".join(f"{d} {n}" for d, n in zip(*np.unique(np.concatenate(groups), return_counts=True))))
    ds = SweepBatches(shards, batch_size=cfg["batch_size"], seed=[cfg["seed"], step], split="train",
                      clamp_modes=cfg["clamp_modes"], heldout=False, support_length=cfg["support_length"],
                      kind_share=cfg.get("kind_share"), long_start_frac=cfg.get("long_start_frac"), **common)
    loader = DataLoader(ds, batch_size=None, num_workers=cfg["workers"], pin_memory=True,
                        prefetch_factor=4 if cfg["workers"] else None, persistent_workers=bool(cfg["workers"]))
    stopper = Stopper(run_dir, deadline(args.stop_at, args.max_hours))
    model.train()
    it = iter(loader)
    last_save, run_loss, run_gn, t_log, n_log = time.time(), 0.0, 0.0, time.time(), 0
    run_stats: dict[str, float] = {}
    while step < cfg["max_steps"]:
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg["grad_accum"]):
            b = to_dev(next(it), dev)
            loss = batch_loss(model, b, cfg["input_noise"])
            (loss / cfg["grad_accum"]).backward()
            run_loss += loss.item() / cfg["grad_accum"]
            for k, x in model.stats.items():         # a sweep latent's KL (nats) and the flow loss alone
                run_stats[k] = run_stats.get(k, 0.0) + x / cfg["grad_accum"]
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]))
        if not math.isfinite(gn):
            log(f"step {step}: grad norm {gn}, skipped")
            continue
        opt.step()
        sched.step()
        ema.update(model)
        step += 1
        run_gn += gn
        n_log += 1
        if step % cfg["log_every"] == 0:
            dt = (time.time() - t_log) / n_log
            extra = {k: x / n_log for k, x in run_stats.items()}
            hist.add("train", step, loss=run_loss / n_log, grad_norm=run_gn / n_log, lr=sched.get_last_lr()[0],
                     s_per_step=dt, **extra)
            log(f"step {step}: loss {run_loss / n_log:.4f}, grad norm {run_gn / n_log:.2f}, "
                f"lr {sched.get_last_lr()[0]:.2e}, {dt:.2f} s/step"
                + "".join(f", {k} {x:.4f}" for k, x in extra.items()))
            run_loss, run_gn, t_log, n_log, run_stats = 0.0, 0.0, time.time(), 0, {}
        if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
            with ema.applied(model):
                v = validate(model, val, dev, groups)
                if cfg.get("sim_every") and step % cfg["sim_every"] == 0:
                    draw_sims(model, val, picks, store, kinds, cfg.get("sim_draws", 8), cfg["sim_ms"],
                              cfg.get("sim_history_noise", 0.1), run_dir / "val" / f"sim_step_{step:06d}.png",
                              f"{run_dir.name} step {step} (EMA weights), simulated from the sweep's start", dev)
            torch.cuda.empty_cache()     # left cached, it pushed training into shared memory (2.5x slower)
            hist.add("val", step, **v)
            log(f"step {step} val: " + ", ".join(f"{k} {x:.4f}" for k, x in v.items() if not k[4:].isdigit()))
            log("  by dandiset: " + ", ".join(f"{k[4:]} {x:.4f}" for k, x in v.items() if k[4:].isdigit()))
            plot(hist.frame(), run_dir / "progress.png", run_dir.name)
            if v["val_loss"] < best:
                best = v["val_loss"]
                save_ema(model, ema, run_dir / "best", step)
            save_last(model, ema, opt, sched, step, best, run_dir)
            last_save = time.time()
        if step % cfg["snapshot_every"] == 0:
            save_ema(model, ema, run_dir / "snapshots" / f"step_{step:06d}", step)
        if time.time() - last_save > 60 * cfg["save_every_minutes"]:
            save_last(model, ema, opt, sched, step, best, run_dir)
            last_save = time.time()
        reason = stopper.check()
        if reason:
            save_last(model, ema, opt, sched, step, best, run_dir)
            log(f"stopped at step {step}: {reason}")
            return 0
    save_last(model, ema, opt, sched, step, best, run_dir)
    save_ema(model, ema, run_dir / "final", step)
    log(f"done at step {step}")
    (run_dir / "DONE").write_text(time.strftime("%c"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
