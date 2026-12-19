"""Fine-tune Chronos-2 on the training shards as a stim->response model (configs/train.yaml).

    uv run python scripts/train.py --resume --stop-at 08:00   # start or continue <run_name>; save + exit at 8 am
    uv run python scripts/train.py --resume --max-hours 3
    uv run python scripts/train.py --set model=autogluon/chronos-2-small run_name=smoke max_steps=500
    uv run python scripts/train.py --resume <run dir> --set max_steps=80000

Stopping: press Ctrl+C once (saves last/ after the current step, then exits; press it again
to quit without saving), create a file named STOP in the run dir, or use --stop-at/--max-hours.
last/ is also saved every save_every_minutes, so a crash or power cut loses at most that much.

Resuming refuses if the shards were rebuilt since the run started (e.g. a dandiset added), since
that changes the data under the run. --allow-shard-change continues anyway: training draws from
the new build, while the model keeps its norm stats and the val set stays the same windows.

Run dir ($PATCHFM_RUNS_ROOT/<run_name>):
  progress.png            training curves, redrawn at every eval
  val/latest.png          forecasts for the same val windows at every eval (val/step_NNNNNN.png keeps each one)
  train.log, history.csv  everything printed and every logged metric, across sessions
  last/                   model + train_state.pt (optimizer, scheduler, step, RNG) for resuming
  best/                   lowest val loss; snapshots/step_NNNNNN/: model-only copies
  val_set.npz             the fixed val windows (patchfm.model.windows.save_eval_set)
  config.yaml, run.json, cell_map.parquet, tb/
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from patchfm import paths
from patchfm.data.shards import ShardStore, _git_commit
from patchfm.data.stimuli import load_stimuli
from patchfm.model.cell_embedder import attach_cell_embedder, attach_cell_reader
from patchfm.model.spike_emd import SpikeEMD
from patchfm.model.sample_head import attach_sample_head
from patchfm.model.spike_head import attach_spike_head
from patchfm.model.chronos2 import META_FILE, forward, load_model, save_model, to_device
from patchfm.model.evaluate import evaluate, headline, plot_examples
from patchfm.model.training import (EMA, History, Stopper, deadline, find_last, freeze_backbone, load_train_state,
                                    load_yaml, lr_factor, param_groups, plot_progress, save_last, shard_changes)
from patchfm.model.windows import (PRENORMALIZED, SUPPORT_SEED, SupportSampler, WindowBatches, eval_windows,
                                   load_eval_set, load_eval_support, range_stats, save_eval_set)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(paths.DEFAULT_TRAIN_CONFIG))
    p.add_argument("--resume", nargs="?", const="", metavar="RUN_DIR",
                   help="continue a run from its last checkpoint; without RUN_DIR, the config's run_name "
                        "(started fresh if it has no checkpoint yet)")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="config overrides (YAML values)")
    p.add_argument("--stop-at", metavar="HH:MM", help="save and exit at this local time")
    p.add_argument("--max-hours", type=float, help="save and exit after this many hours")
    p.add_argument("--allow-shard-change", action="store_true",
                   help="resume even though the shards were rebuilt since the run started")
    args = p.parse_args()
    overrides = {k: load_yaml(v) for k, v in (s.split("=", 1) for s in args.set)}

    cfg = {**load_yaml(Path(args.config).read_text()), **overrides}
    if args.resume is None:
        run_dir = paths.runs_root() / cfg["run_name"]
        if run_dir.exists():
            p.error(f"{run_dir} exists; continue it with --resume, or choose another run_name")
    else:
        run_dir = Path(args.resume) if args.resume else paths.runs_root() / cfg["run_name"]
        if args.resume and not run_dir.is_dir():
            p.error(f"no run at {run_dir}")
        if (run_dir / "config.yaml").exists():
            cfg = {**load_yaml((run_dir / "config.yaml").read_text()), **overrides}
    ckpt = find_last(run_dir) if run_dir.exists() else None
    loss_space = cfg.get("loss_space", "arcsinh")
    if loss_space == "linear" and cfg["norm"] not in PRENORMALIZED:
        p.error(f"loss_space linear needs norm {' or '.join(PRENORMALIZED)}: with instance norm the forecasts "
                "are in mV/pA, not shared units")
    shards = paths.shards_root() / cfg["shards"]
    store = ShardStore(shards)
    changes = []
    if ckpt:
        ck_meta = json.loads((ckpt / META_FILE).read_text())
        run_info = json.loads((run_dir / "run.json").read_text())
        # the manifest's stats when the run started (older runs: the checkpoint's, which were the same)
        changes = shard_changes(run_info, run_info.get("shards_norm_stats", ck_meta.get("norm_stats")), store.manifest)
        if changes and not args.allow_shard_change:
            p.error(f"the shards at {shards} changed since {run_dir.name} started:\n  " + "\n  ".join(changes)
                    + "\nStart a new run, or pass --allow-shard-change to continue this one on the new build "
                      "(it keeps its norm stats and val set).")
    (run_dir / "val").mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(run_dir / "train.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    C, H, bs, accum = cfg["context_len"], cfg["horizon"], cfg["batch_size"], cfg["grad_accum"]
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    model, meta = load_model(ckpt or cfg["model"], cfg["norm"])
    # Norm stats belong to the model: a checkpoint keeps the ones it was trained with, else this build's.
    meta.setdefault("norm_stats", store.manifest["norm_stats"])
    if not ckpt and cfg.get("response_range_mV"):
        meta["norm_stats"] = range_stats(meta["norm_stats"], cfg["response_range_mV"])
    store.norm_stats = meta["norm_stats"]
    meta.update(base_model=cfg["model"], shards_version=store.manifest["version"], context_len=C, horizon=H,
                clamp_modes=cfg["clamp_modes"], loss_space=loss_space, ema_decay=cfg.get("ema_decay", 0),
                support_sweeps=cfg.get("support_sweeps", 0), support_mode=cfg.get("support_mode", "rows"),
                support_candidates=cfg.get("support_candidates", 8), spike_frac=cfg.get("spike_frac", 0.0),
                support_pick=cfg.get("support_pick", "varied"), rest_frac=cfg.get("rest_frac", 0.0),
                spike_weight=cfg.get("spike_weight", 0.0), spike_tau_ms=cfg.get("spike_tau_ms", 5.0),
                spike_loss=cfg.get("spike_loss", "vr"),
                spike_emd=SpikeEMD(weight=cfg.get("spike_emd_weight", 0.0), theta_mV=cfg.get("spike_emd_theta_mV", 0.0),
                                   width_mV=cfg.get("spike_emd_width_mV", 5.0),
                                   rearm_mV=cfg.get("spike_emd_rearm_mV", 20.0), dt_ms=1e3 / store.rate_hz,
                                   hard=cfg.get("spike_emd_hard", False)).to_dict(),
                run=str(run_dir))
    spike_emd = SpikeEMD(**meta["spike_emd"])
    if meta["support_sweeps"] and meta["support_mode"] == "embed" and not hasattr(model, "cell_embedder"):
        attach_cell_embedder(model)   # a checkpoint that has one brings it along (load_model)
    if cfg.get("cell_reader") and not hasattr(model, "cell_reader"):
        if not (meta["support_sweeps"] and meta["support_mode"] == "embed"):
            p.error("cell_reader needs support_sweeps > 0 and support_mode: embed")
        attach_cell_reader(model, width=cfg.get("reader_width", 256), layers=cfg.get("reader_layers", 2))
    if meta["spike_weight"] and not hasattr(model, "spike_head"):
        attach_spike_head(model, store.rate_hz, tau_ms=meta["spike_tau_ms"], loss_kind=meta["spike_loss"])
    if hasattr(model, "spike_head"):
        model.spike_head.loss_weight, model.spike_head.loss_kind = meta["spike_weight"], meta["spike_loss"]
    if cfg.get("sample_head") and not hasattr(model, "sample_head"):
        common = dict(n_samples=cfg.get("sample_n", 8), width=cfg.get("sample_width", 256),
                      layers=cfg.get("sample_layers", 3))
        if cfg.get("sample_kind", "energy") == "flow":
            attach_sample_head(model, store.rate_hz, kind="flow", scale=cfg.get("flow_scale", 0.02),
                               transform=cfg.get("flow_transform", "arcsinh"),
                               linear_scale=cfg.get("flow_linear_scale", 1.0), **common)
        else:
            attach_sample_head(model, store.rate_hz, kind="energy", noise_dim=cfg.get("sample_noise_dim", 32),
                               local_noise=cfg.get("sample_local_noise", False),
                               tau_ms=cfg.get("spike_tau_ms", 5.0), theta_mV=spike_emd.theta_mV,
                               width_mV=spike_emd.width_mV, rearm_mV=spike_emd.rearm_mV, **common)
    if hasattr(model, "sample_head"):   # weights and sample count follow the config, also on resume
        sh = model.sample_head
        sh.weight = cfg.get("sample_weight", 1.0)
        sh.n_samples, sh.detach_tokens = cfg.get("sample_n", sh.n_samples), cfg.get("sample_detach", False)
        if sh.kind == "flow":
            sh.steps, sh.draws = cfg.get("flow_steps", sh.steps), cfg.get("flow_draws", sh.draws)
            sh.solver, sh.clip = cfg.get("flow_solver", sh.solver), cfg.get("flow_clip", sh.clip)
            sh.lowpass_khz = cfg.get("flow_lowpass_khz", sh.lowpass_khz)
            sh.t_min, sh.grid_power = cfg.get("flow_t_min", sh.t_min), cfg.get("flow_grid_power", sh.grid_power)
            sh.grid_share = cfg.get("flow_grid_share", sh.grid_share)
            label = sh.transform_label()
            sh.set_transform(cfg.get("flow_transform", sh.transform), cfg.get("flow_scale", sh.scale),
                             cfg.get("flow_linear_scale", sh.linear_scale))
            if sh.transform_label() != label:
                log(f"WARNING: the loaded flow head was trained on {label}; the config's scale is {sh.transform_label()}, "
                    "which it has to learn again")
        else:
            sh.spike_weight = cfg.get("sample_spike_weight", 0.0)
            sh.diff_lags = tuple(int(k) for k in cfg.get("sample_diff_lags", ()) or ())
            sh.diff_weight = cfg.get("sample_diff_weight", 0.0)
    if cfg.get("freeze_backbone"):
        freeze_backbone(model)
    else:
        model.train()
    opt = torch.optim.AdamW(param_groups(model, cfg["weight_decay"], cfg["lr"], cfg.get("embedder_lr_mult", 1.0),
                                         cfg.get("sample_lr"), cfg.get("reader_lr")),
                            lr=cfg["lr"], fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    ema = EMA(model, cfg["ema_decay"]) if cfg.get("ema_decay") else None
    weights = "ema" if ema else "raw"   # which weights best/ and snapshots/ hold
    step, best, ema_started = 0, float("inf"), False
    if ckpt:
        st = load_train_state(ckpt, opt, sched, ema)
        step, best = st["step"], st["best_val_loss"]
        ema_started = ema is not None and "ema" not in st
    else:
        store.cells[["cell_uid", "cell_idx"]].to_parquet(run_dir / "cell_map.parquet", index=False)
        run_info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": _git_commit(),
                    "shards": str(shards), "shards_created": store.manifest["created"],
                    "shards_dandisets": sorted(d["id"] for d in store.manifest["dandisets"]),
                    "shards_norm_stats": store.manifest["norm_stats"],
                    "shards_git_commit": store.manifest["git_commit"], "torch": torch.__version__,
                    "chronos_forecasting": version("chronos-forecasting"), "gpu": torch.cuda.get_device_name(0)}
        (run_dir / "run.json").write_text(json.dumps(run_info, indent=1))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    until = deadline(args.stop_at, args.max_hours)
    stopper = Stopper(run_dir, until)
    history = History(run_dir / "history.csv", resume_step=step)
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} {'resuming from ' + ckpt.name + ' at step ' + str(step) if ckpt else 'new run'}: "
        f"{run_dir}\n{meta['base_model']} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M), norm {cfg['norm']}, "
        f"context {C}, horizon {H}, batch {bs}x{accum}, {cfg['max_steps']} steps"
        + (f"; stopping at {until:%a %H:%M}" if until else ""))
    if changes:
        log("WARNING: continuing on rebuilt shards (--allow-shard-change):\n  " + "\n  ".join(changes))
        run_info.setdefault("shard_changes", []).append({"step": step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                                         "changes": changes})
        run_info.update(shards_created=store.manifest["created"], shards_norm_stats=store.manifest["norm_stats"],
                        shards_dandisets=sorted(d["id"] for d in store.manifest["dandisets"]))
        (run_dir / "run.json").write_text(json.dumps(run_info, indent=1))
    cc = meta["norm_stats"].get("CC", {}).get("response")
    if cc:
        log(f"CC response in model units: (V - {cc['mean']:.1f} mV) / {cc['std']:.1f} mV")
    if ema_started:
        log(f"EMA of the weights (decay {ema.decay}) starts here, from the step-{step} weights")
    k_support, support_mode, n_cand = meta["support_sweeps"], meta["support_mode"], cfg.get("support_candidates", 8)
    if meta["spike_frac"]:
        log(f"{meta['spike_frac']:.0%} of each batch is drawn among windows with a spike in the horizon"
            + (", apart from the windows from rest" if meta["rest_frac"] else ""))
    if meta["rest_frac"]:
        log(f"{meta['rest_frac']:.0%} of each batch starts from rest just before a stimulus")
    if meta["spike_weight"]:
        head_loss = (f"van Rossum loss (tau {model.spike_head.tau / (store.rate_hz * 1e-3):g} ms)"
                     if meta["spike_loss"] == "vr" else "earth mover's loss (counts kept, mean over the horizon)")
        log(f"spike head ({sum(p.numel() for p in model.spike_head.parameters()) / 1e6:.2f}M parameters): "
            f"{head_loss} x {meta['spike_weight']:g}")
    if spike_emd.weight:
        log(f"spike EMD loss on the median (spike-ms) x {spike_emd.weight:g}: soft spikes at {spike_emd.theta_mV:g} mV "
            f"(width {spike_emd.width_mV:g} mV, rearm {spike_emd.rearm_mV:g} mV below"
            + ("; counted whole, soft gradient)" if spike_emd.hard else ")"))
    if k_support:
        log(f"each example gets {k_support} support window(s) from other sweeps of the same cell, "
            + ("through a cell embedder "
               f"({sum(p.numel() for p in model.cell_embedder.parameters()) / 1e6:.2f}M parameters, "
               f"lr x{cfg.get('embedder_lr_mult', 1.0):g})" if support_mode == "embed" else "as extra rows")
            + {"spread": ", showing steps over the cell's range of currents and its other kinds of stimulus",
               "near": ", up to half of them nearest to the target's stimulus, the others showing steps over the cell's "
                       "range of currents and its other kinds of stimulus"}.get(meta["support_pick"], ""))
    if hasattr(model, "cell_reader"):
        log(f"cell reader ({sum(p.numel() for p in model.cell_reader.parameters()) / 1e6:.2f}M parameters): the forecast "
            f"tokens look up the support windows; lr {cfg.get('reader_lr') or cfg.get('sample_lr') or cfg['lr']:g}")

    needs_mV = hasattr(model, "sample_head") and bool(getattr(model.sample_head, "spike_weight", 0))   # resp_loc_scale
    if hasattr(model, "sample_head"):
        sh = model.sample_head
        log(f"sample head ({sum(p.numel() for p in sh.parameters()) / 1e6:.2f}M parameters): {sh.n_samples} samples, "
            + (f"flow matching x {sh.weight:g} ({sh.transform_label()}, "
               f"{sh.draws} noise draws per window"
               + (f", {sh.grid_share:.0%} of them at the sampler's times" if sh.grid_share else "") + f", {sh.solver} sampler"
               + (f" on the time grid (i / steps)^{sh.grid_power:g}" if sh.grid_power != 1 else "")
               + (f", started from t = {sh.t_min:g}" if sh.t_min else "")
               + (f", residual clipped to +/-{sh.clip:g}" if sh.clip else "")
               + (f", low-passed at {sh.lowpass_khz:g} kHz" if sh.lowpass_khz else "") + ", "
               f"{sh.steps} steps to sample)" if sh.kind == "flow" else f"energy score x {sh.weight:g}")
            + (f", on differences at lags {list(sh.diff_lags)} x {sh.diff_weight:g}"
               if getattr(sh, "diff_weight", 0) else "")
            + (f", on van Rossum-filtered soft spikes x {sh.spike_weight:g}" if getattr(sh, "spike_weight", 0) else "")
            + (" (only what comes after the encoder trains, on a frozen backbone in eval mode)" if cfg.get("freeze_backbone")
               else " (backbone frozen to it)" if sh.detach_tokens else "")
            + f"; lr {cfg.get('sample_lr') or cfg['lr'] * cfg.get('embedder_lr_mult', 1.0):g}")
    workers = cfg["workers"]
    data = DataLoader(
        WindowBatches(shards, batch_size=bs, context_len=C, horizon=H, norm=cfg["norm"], seed=[cfg["seed"], step],
                      clamp_modes=cfg["clamp_modes"], norm_stats=meta["norm_stats"], support_sweeps=k_support,
                      support_mode=support_mode, support_candidates=n_cand, spike_frac=meta["spike_frac"],
                      spike_train=hasattr(model, "spike_head"), spike_emd=bool(spike_emd.weight) or needs_mV,
                      rest_frac=meta["rest_frac"], support_pick=meta["support_pick"]),
        batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None)
    val_path = run_dir / "val_set.npz"
    if val_path.exists():
        val_w, val_r = load_eval_set(val_path, store)
        val_support = load_eval_support(val_path, store) if k_support else None
        if val_w.shape[1] < C + H:
            p.error(f"{val_path} holds {val_w.shape[1]}-sample windows; context + horizon is now {C + H}")
        if k_support and (val_support is None or val_support[1].shape[1] < k_support):
            p.error(f"{val_path} has fewer than support_sweeps={k_support} support windows per window")
    else:
        val_w, val_r = eval_windows(store, cfg["eval_windows"], C + H, split="val", clamp_modes=cfg["clamp_modes"],
                                    seed=cfg["eval_seed"])
        val_support = None
        if k_support:   # its own rng, so the val windows are the same as a run without support
            val_support = SupportSampler(store, C + H, split="val", clamp_modes=cfg["clamp_modes"],
                                         stimuli=load_stimuli(store) if meta["support_pick"] != "varied" else None,
                                         near=meta["support_pick"] == "near").sample(
                np.random.default_rng([cfg["eval_seed"], SUPPORT_SEED]), val_r, k_support, n_cand)
        save_eval_set(val_path, store, val_w, val_r, val_support)
    writer = SummaryWriter(run_dir / "tb", purge_step=step + 1 if ckpt else 0)

    def averaged():
        """The model with its EMA weights inside the block (or as is, without EMA)."""
        return ema.applied(model) if ema else nullcontext(model)

    def run_eval() -> dict:
        """Val metrics of the EMA weights; with eval_raw, also loss and CRPS of the raw weights."""
        raw = {}
        if ema and cfg.get("eval_raw", True):
            df, extra = evaluate(model, cfg["norm"], store, val_w, val_r, C, H, batch_size=bs, loss_space=loss_space,
                                 support=val_support, support_mode=support_mode, spike_emd=spike_emd, samples=False)
            raw = {f"raw_{k}": v for k, v in headline(df, extra["loss"]).items() if k in ("loss", "cc_crps")}
        with averaged():
            df, extra = evaluate(model, cfg["norm"], store, val_w, val_r, C, H, batch_size=bs, loss_space=loss_space,
                                 support=val_support, support_mode=support_mode, spike_emd=spike_emd)
        head = headline(df, extra["loss"])
        for k, v in {**head, **raw}.items():
            writer.add_scalar(f"val/{k}", v, step)
        history.add("val", step, **head, **raw)
        png = run_dir / "val" / f"step_{step:06d}.png"
        plot_examples(extra["examples"], store, C, png, f"{run_dir.name} step {step}" + (" (EMA weights)" if ema else ""))
        shutil.copyfile(png, run_dir / "val" / "latest.png")
        plot_progress(history.frame(), run_dir / "progress.png", run_dir.name, cfg["grad_clip"])
        log(f"[{step}] val " + " ".join(f"{k} {v:.4g}" for k, v in {**head, **raw}.items()))
        return head

    saved_step = step
    last_save = time.time()

    def checkpoint() -> None:
        nonlocal saved_step, last_save
        t = time.time()
        save_last(model, opt, sched, step, best, run_dir, meta, H, ema)
        saved_step, last_save = step, time.time()
        log(f"[{step}] saved last/ ({last_save - t:.0f} s)")

    it = iter(data)
    t_log, paused, n_micro = time.time(), 0.0, 0
    loss_sum = torch.zeros((), device="cuda")
    part_sums: dict[str, torch.Tensor] = {}   # the loss's terms (forward's parts), for the log
    bad_steps, gn = 0, torch.zeros(())
    total_mem = torch.cuda.get_device_properties(0).total_memory
    reason = None
    try:
        if step == 0:
            run_eval()
        while step < cfg["max_steps"] and not stopper.check():
            for _ in range(accum):
                b = to_device(next(it), "cuda")
                parts = {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _, _ = forward(model, b, loss_space, spike_emd, parts)
                (loss / accum).backward()
                loss_sum += loss.detach()
                for k, v in parts.items():
                    part_sums[k] = part_sums.get(k, 0.0) + v
                n_micro += 1
            if hasattr(model, "sample_head"):   # clipped on its own: its gradient would throttle the backbone's
                head_params = list(model.sample_head.parameters())
                gn_sample = torch.nn.utils.clip_grad_norm_(head_params, cfg.get("sample_grad_clip", cfg["grad_clip"]))
                ids = {id(p) for p in head_params}
                gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if id(p) not in ids],
                                                    cfg["grad_clip"])
                gn = gn if torch.isfinite(gn_sample) else gn_sample
            else:
                gn_sample = None
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            if torch.isfinite(gn):
                opt.step()
                if ema:
                    ema.update(model)
                bad_steps = 0
            else:
                bad_steps += 1
                log(f"[{step}] non-finite grad norm; step skipped")
                if bad_steps >= 20:
                    raise RuntimeError("20 consecutive non-finite steps")
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1

            if step % 10 == 0 and torch.cuda.max_memory_allocated() > 0.85 * total_mem:
                log(f"WARNING: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of {total_mem / 2**30:.0f} GiB. "
                    "On Windows the driver spills into system RAM instead of failing, which is ~20x slower. "
                    "Lower batch_size and raise grad_accum.")
                torch.cuda.reset_peak_memory_stats()
            if step % cfg["log_every"] == 0:
                dt = time.time() - t_log - paused
                vals = {"loss": float(loss_sum) / n_micro, "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
                        **({"grad_norm_sample": float(gn_sample)} if gn_sample is not None else {}),
                        "windows_per_s": n_micro * bs / dt, "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
                if len(part_sums) > 1:   # quantile alone is the loss
                    vals.update({f"loss_{k}": float(v) / n_micro for k, v in part_sums.items()})
                for k, v in vals.items():
                    writer.add_scalar(f"train/{k}", v, step)
                history.add("train", step, **vals)
                log(f"[{step}] loss {vals['loss']:.4f} lr {vals['lr']:.2e} gn {vals['grad_norm']:.2f} "
                    f"{vals['windows_per_s']:.0f} win/s {dt / (n_micro / accum):.2f} s/step")
                t_log, paused, n_micro = time.time(), 0.0, 0
                loss_sum.zero_()
                part_sums.clear()
            t0 = time.time()
            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                head = run_eval()
                if head["loss"] < best:
                    best = head["loss"]
                    with averaged():
                        save_model(model, run_dir / "best", {**meta, "step": step, "val": head, "weights": weights}, H)
            if step % cfg["snapshot_every"] == 0:
                with averaged():
                    save_model(model, run_dir / "snapshots" / f"step_{step:06d}",
                               {**meta, "step": step, "weights": weights}, H)
            if time.time() - last_save >= cfg["save_every_minutes"] * 60 or step == cfg["max_steps"]:
                checkpoint()
            paused += time.time() - t0
        reason = stopper.check() or "max_steps reached"
    except KeyboardInterrupt:
        log(f"[{step}] second Ctrl+C: exiting without saving; last/ is from step {saved_step}")
        writer.close()
        return 1
    except Exception as e:  # noqa: BLE001
        if not stopper.reason:
            raise
        # Ctrl+C also reaches the DataLoader workers, so the step in progress can fail; drop it.
        reason = stopper.reason
        log(f"[{step}] {type(e).__name__} after the stop request; dropping the step in progress")
    if saved_step != step:
        checkpoint()
    plot_progress(history.frame(), run_dir / "progress.png", run_dir.name, cfg["grad_clip"])
    writer.close()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')} stopped at step {step}/{cfg['max_steps']} ({reason}); best val loss {best:.4f}"
        + (f"\nresume: uv run python scripts/train.py --resume {run_dir}" if step < cfg["max_steps"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
