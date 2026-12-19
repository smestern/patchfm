"""Evaluate a Chronos-2 model (hub id or fine-tuned checkpoint) as a stim->response forecaster.

The window set is fixed by --split/--n/--seed/--context/--horizon, so runs are comparable.
Writes <out>/report.md, metrics.parquet and example plots.

    uv run python scripts/evaluate.py --model amazon/chronos-2 --norm instance
    uv run python scripts/evaluate.py --model amazon/chronos-2 --norm fixed
    uv run python scripts/evaluate.py --model <run>/best --split heldout_sweeps

A checkpoint's calibration.json (scripts/calibrate.py) is applied unless --no-calibration.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from patchfm import paths
from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import load_stimuli
from patchfm.model.calibration import load_calibration
from patchfm.model.chronos2 import load_model, quantile_levels
from patchfm.model.evaluate import evaluate, headline, plot_examples, summarize
from patchfm.model.windows import NORMS, PRENORMALIZED, SUPPORT_SEED, SupportSampler, eval_windows

SPLITS = {  # name -> (split, heldout)
    "val": ("val", None),
    "test": ("test", None),
    "heldout_sweeps": ("train", True),   # unseen sweeps of training cells
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF hub id or checkpoint dir")
    p.add_argument("--norm", choices=NORMS, help="default: the checkpoint's, else instance")
    p.add_argument("--shards", default="v1_25k_f16", help="shard version under $PATCHFM_SHARDS_ROOT, or a path")
    p.add_argument("--split", choices=list(SPLITS), default="val")
    p.add_argument("--clamp-modes", nargs="+", default=["CC", "I0"])
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--horizon", type=int, default=1024)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--spike-threshold", type=float, default=-20.0, help="mV")
    p.add_argument("--no-calibration", action="store_true", help="ignore the checkpoint's calibration.json")
    p.add_argument("--flow-lowpass-khz", type=float, help="low-pass a flow head's samples at this many kHz; 0: none "
                   "(default: the checkpoint's)")
    p.add_argument("--flow-t-min", type=float, help="a flow head's t_min: before it, sample from the end point "
                   "predicted there (default: the checkpoint's)")
    p.add_argument("--flow-grid-power", type=float, help="a flow head's sampling times: (i / steps)^this "
                   "(default: the checkpoint's)")
    p.add_argument("--out", help="output dir (default: $PATCHFM_RUNS_ROOT/eval/<model>_<norm>_C<C>_H<H>_<split>)")
    args = p.parse_args()

    shards = Path(args.shards) if Path(args.shards).is_dir() else paths.shards_root() / args.shards
    model, meta = load_model(args.model, args.norm)
    flow = {"lowpass_khz": args.flow_lowpass_khz, "t_min": args.flow_t_min, "grid_power": args.flow_grid_power}
    flow = {k: v for k, v in flow.items() if v is not None}
    if flow:
        if getattr(getattr(model, "sample_head", None), "kind", None) != "flow":
            p.error("--flow-lowpass-khz, --flow-t-min and --flow-grid-power need a checkpoint with a flow head")
        for k, v in flow.items():
            setattr(model.sample_head, k, (v or None) if k == "lowpass_khz" else v)
    # A fine-tuned checkpoint carries the norm stats it was trained with; a later rebuild may differ.
    store = ShardStore(shards, meta.get("norm_stats") if meta["norm"] in PRENORMALIZED else None)
    cal = None if args.no_calibration or not Path(args.model).is_dir() else load_calibration(Path(args.model),
                                                                                             quantile_levels(model))
    tag = re.sub(r"[^\w.-]+", "_", str(args.model).strip("/\\"))[-60:] + ("_cal" if cal is not None else "")
    out = Path(args.out) if args.out else paths.runs_root() / "eval" / f"{tag}_{meta['norm']}_C{args.context}_H{args.horizon}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    split, heldout = SPLITS[args.split]
    t0 = time.time()
    w, rows = eval_windows(store, args.n, args.context + args.horizon, split=split, clamp_modes=args.clamp_modes,
                           heldout=heldout, seed=args.seed)
    support = None
    if meta.get("support_sweeps"):   # windows from other sweeps of each window's cell, as in training
        support = SupportSampler(store, args.context + args.horizon, split=split, clamp_modes=args.clamp_modes,
                                 stimuli=load_stimuli(store) if meta.get("support_pick", "varied") != "varied" else None,
                                 near=meta.get("support_pick") == "near").sample(
            np.random.default_rng([args.seed, SUPPORT_SEED]), rows, meta["support_sweeps"],
            meta.get("support_candidates", 8))
    print(f"{len(rows)} {args.split} windows loaded in {time.time() - t0:.0f} s; evaluating {args.model} "
          f"({meta['norm']} norm, {'calibrated' if cal is not None else 'uncalibrated'})")
    t0 = time.time()
    df, extra = evaluate(model, meta["norm"], store, w, rows, args.context, args.horizon, batch_size=args.batch,
                         spike_threshold_mV=args.spike_threshold, loss_space=meta.get("loss_space", "arcsinh"),
                         calibration=cal, support=support, support_mode=meta.get("support_mode", "rows"))
    print(f"done in {time.time() - t0:.0f} s")

    df.to_parquet(out / "metrics.parquet", index=False)
    head = headline(df, extra["loss"])
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "meta": meta, "headline": head,
                                                  "calibration": None if cal is None else cal.tolist()},
                                                 indent=1, default=str))
    plot_examples(extra["examples"], store, args.context, out / "examples.png",
                  f"{args.model} ({meta['norm']} norm), {args.split}: context {args.context}, horizon {args.horizon} samples")

    ms = 1e3 / store.rate_hz
    fam = summarize(df, ("dandiset_id", "clamp_mode", "stim_family"))
    fam = fam[fam.windows >= 10].sort_values("windows", ascending=False).head(25)
    L = [f"# Eval: {args.model}\n",
         f"Norm `{meta['norm']}`; shards `{shards}`; split **{args.split}** ({len(rows)} windows, seed {args.seed}); "
         f"context {args.context} ({args.context * ms:.0f} ms), horizon {args.horizon} ({args.horizon * ms:.0f} ms).\n",
         "Metrics are means over windows in response units (mV for CC/I0). `crps` is the quantile CRPS. "
         "`pers_*` is the persistence baseline (it repeats the last context value; its CRPS is the MAE). "
         "Spike metrics use the median forecast, with spikes counted as upward crossings of "
         f"{args.spike_threshold:g} mV. `gamma` is the Kistler coincidence factor (+/-2 ms). `gamma_early` is the "
         "same over the first 20 ms of the horizon, and `peak_err_early` is how far the median falls short of the "
         "recorded spike peaks there (mV, within +/-2 ms of each spike).\n",
         "## Headline (CC/I0)\n", "\n".join(f"- {k}: {v:.4g}" for k, v in head.items()), "",
         "## By dandiset and clamp mode\n", summarize(df).round(3).to_markdown(), "",
         "## By stimulus family (>= 10 windows)\n", fam.round(3).to_markdown(), "",
         "## Examples\n", "![examples](examples.png)\n"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(f"  {k}: {v:.4g}" for k, v in head.items()))
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
