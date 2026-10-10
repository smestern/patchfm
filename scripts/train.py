"""Fine-tune Chronos-2 on the training shards as a stim->response model (configs/train.yaml).

    uv run python scripts/train.py                                    # new run: $PATCHFM_RUNS_ROOT/<run_name>
    uv run python scripts/train.py --set model=autogluon/chronos-2-small run_name=smoke max_steps=500
    uv run python scripts/train.py --resume <run dir> [--set max_steps=80000]

Ctrl+C saves last/ and exits; resume continues from there. Run layout:
  config.yaml, run.json      resolved config; data and code provenance
  cell_map.parquet           cell_uid -> cell_idx of the shards trained on
  tb/                        TensorBoard (uv run tensorboard --logdir <runs root>)
  last/                      model + train_state.pt (optimizer, scheduler, step)
  best/                      lowest val loss
  val/step_NNNNNN.png        example val forecasts at each eval
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from patchfm import paths
from patchfm.data.shards import ShardStore, _git_commit
from patchfm.model.chronos2 import forward, load_model, save_model, to_device
from patchfm.model.evaluate import evaluate, headline, plot_examples
from patchfm.model.windows import WindowBatches, eval_windows


def lr_factor(cfg: dict):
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


def save_last(model, opt, sched, step: int, best: float, run_dir: Path, meta: dict, horizon: int) -> None:
    tmp, last = run_dir / "last.tmp", run_dir / "last"
    if tmp.exists():
        shutil.rmtree(tmp)
    save_model(model, tmp, {**meta, "step": step}, horizon)
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step, "best_val_loss": best},
               tmp / "train_state.pt")
    if last.exists():
        shutil.rmtree(last)
    tmp.rename(last)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(paths.DEFAULT_TRAIN_CONFIG))
    p.add_argument("--resume", help="run dir to continue from its last/ checkpoint")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="config overrides (YAML values)")
    args = p.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}

    if args.resume:
        run_dir = Path(args.resume)
        cfg = {**yaml.safe_load((run_dir / "config.yaml").read_text()), **overrides}
    else:
        cfg = {**yaml.safe_load(Path(args.config).read_text()), **overrides}
        run_dir = paths.runs_root() / cfg["run_name"]
        if run_dir.exists():
            p.error(f"{run_dir} exists; pass --resume {run_dir} or choose another run_name")
    shards = paths.shards_root() / cfg["shards"]
    store = ShardStore(shards)
    C, H, bs, accum = cfg["context_len"], cfg["horizon"], cfg["batch_size"], cfg["grad_accum"]

    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    model, meta = load_model(run_dir / "last" if args.resume else cfg["model"], cfg["norm"])
    meta.update(base_model=cfg["model"], shards_version=store.manifest["version"], context_len=C, horizon=H,
                clamp_modes=cfg["clamp_modes"], run=str(run_dir))
    model.train()
    opt = torch.optim.AdamW(param_groups(model, cfg["weight_decay"]), lr=cfg["lr"], fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    step, best = 0, float("inf")
    if args.resume:
        st = torch.load(run_dir / "last" / "train_state.pt", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        step, best = st["step"], st["best_val_loss"]
        print(f"resuming {run_dir} at step {step}")
    else:
        run_dir.mkdir(parents=True)
        (run_dir / "val").mkdir()
        store.cells[["cell_uid", "cell_idx"]].to_parquet(run_dir / "cell_map.parquet", index=False)
        run_info = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": _git_commit(),
                    "shards": str(shards), "shards_created": store.manifest["created"],
                    "shards_git_commit": store.manifest["git_commit"], "torch": torch.__version__,
                    "chronos_forecasting": version("chronos-forecasting"), "gpu": torch.cuda.get_device_name(0)}
        (run_dir / "run.json").write_text(json.dumps(run_info, indent=1))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"run: {run_dir}\nmodel: {meta['base_model']} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M), "
          f"norm {cfg['norm']}, context {C}, horizon {H}, batch {bs}x{accum}")

    workers = cfg["workers"]
    data = DataLoader(
        WindowBatches(shards, batch_size=bs, context_len=C, horizon=H, norm=cfg["norm"], seed=[cfg["seed"], step],
                      clamp_modes=cfg["clamp_modes"]),
        batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
        prefetch_factor=4 if workers else None)
    val_w, val_r = eval_windows(store, cfg["eval_windows"], C + H, split="val", clamp_modes=cfg["clamp_modes"],
                                seed=cfg["eval_seed"])
    writer = SummaryWriter(run_dir / "tb", purge_step=step if args.resume else None)

    def run_eval():
        df, extra = evaluate(model, cfg["norm"], store, val_w, val_r, C, H, batch_size=bs)
        head = headline(df, extra["loss"])
        for k, v in head.items():
            writer.add_scalar(f"val/{k}", v, step)
        plot_examples(extra["examples"], store, C, run_dir / "val" / f"step_{step:06d}.png", f"{run_dir.name} step {step}")
        print(f"[{step}] val " + " ".join(f"{k} {v:.4g}" for k, v in head.items()), flush=True)
        return head

    it = iter(data)
    t_log, loss_sum, n_loss, bad_steps = time.time(), torch.zeros((), device="cuda"), 0, 0
    total_mem = torch.cuda.get_device_properties(0).total_memory
    try:
        if step == 0:
            run_eval()
        while step < cfg["max_steps"]:
            for _ in range(accum):
                b = to_device(next(it), "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = forward(model, b)
                (loss / accum).backward()
                loss_sum += loss.detach()
                n_loss += 1
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            if torch.isfinite(gn):
                opt.step()
                bad_steps = 0
            else:
                bad_steps += 1
                print(f"[{step}] non-finite grad norm; step skipped", flush=True)
                if bad_steps >= 20:
                    raise RuntimeError("20 consecutive non-finite steps")
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1

            if step == 10 and torch.cuda.max_memory_allocated() > 0.85 * total_mem:
                print(f"WARNING: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB of {total_mem / 2**30:.0f} GiB. "
                      "On Windows the driver spills into system RAM instead of failing, which is ~20x slower. "
                      "Lower batch_size and raise grad_accum.", flush=True)
            if step % cfg["log_every"] == 0:
                dt = time.time() - t_log
                train_loss = float(loss_sum) / n_loss
                rate = cfg["log_every"] * accum * bs / dt
                writer.add_scalar("train/loss", train_loss, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)
                writer.add_scalar("train/grad_norm", float(gn), step)
                writer.add_scalar("train/windows_per_s", rate, step)
                writer.add_scalar("train/peak_mem_gib", torch.cuda.max_memory_allocated() / 2**30, step)
                print(f"[{step}] loss {train_loss:.4f} lr {sched.get_last_lr()[0]:.2e} gn {float(gn):.2f} "
                      f"{rate:.0f} win/s {dt / cfg['log_every']:.2f} s/step", flush=True)
                t_log, loss_sum, n_loss = time.time(), torch.zeros((), device="cuda"), 0
            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                head = run_eval()
                if head["loss"] < best:
                    best = head["loss"]
                    save_model(model, run_dir / "best", {**meta, "step": step, "val": head}, H)
                t_log = time.time()
            if step % cfg["save_every"] == 0 or step == cfg["max_steps"]:
                save_last(model, opt, sched, step, best, run_dir, meta, H)
                t_log = time.time()
    except KeyboardInterrupt:
        print(f"interrupted at step {step}; saving last/", flush=True)
        save_last(model, opt, sched, step, best, run_dir, meta, H)
    writer.close()
    print(f"done: step {step}, best val loss {best:.4f}; {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
