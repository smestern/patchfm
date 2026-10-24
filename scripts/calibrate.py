"""Fit post-hoc quantile calibration for a checkpoint (patchfm.model.calibration) and check it on val.

The scales are fitted on held-out sweeps of training cells (unseen by the model, and not the val set),
written to <checkpoint>/calibration.json, and then scripts/evaluate.py applies them by default.

    uv run python scripts/calibrate.py --model E:\\patchfm_data\\runs\\c2_ft_v4\\best
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from patchfm import paths
from patchfm.data.shards import ShardStore
from patchfm.model.calibration import apply_spread_scales, fit_spread_scales, save_calibration
from patchfm.model.chronos2 import load_model, quantile_levels
from patchfm.model.evaluate import evaluate, headline, predict_quantiles
from patchfm.model.windows import (PRENORMALIZED, RESP, SUPPORT_SEED, SupportSampler, eval_windows, load_eval_set,
                                   load_eval_support)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="fine-tuned checkpoint dir")
    p.add_argument("--shards", default="v1_25k_f16", help="shard version under $PATCHFM_SHARDS_ROOT, or a path")
    p.add_argument("--n", type=int, default=2048, help="held-out-sweep windows to fit on")
    p.add_argument("--seed", type=int, default=1, help="window draw (0 is the default evaluate.py set)")
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    ckpt = Path(args.model)
    shards = Path(args.shards) if Path(args.shards).is_dir() else paths.shards_root() / args.shards
    model, meta = load_model(ckpt)
    store = ShardStore(shards, meta.get("norm_stats") if meta["norm"] in PRENORMALIZED else None)
    C, H, modes = meta["context_len"], meta["horizon"], meta.get("clamp_modes", ["CC", "I0"])
    quantiles = quantile_levels(model)

    t0 = time.time()
    w, rows = eval_windows(store, args.n, C + H, split="train", heldout=True, clamp_modes=modes, seed=args.seed)
    k = meta.get("support_sweeps", 0)

    def support_for(split, r, seed):
        if not k:
            return None
        return SupportSampler(store, C + H, split=split, clamp_modes=modes).sample(
            np.random.default_rng([seed, SUPPORT_SEED]), r, k, meta.get("support_candidates", 8))

    q = predict_quantiles(model, meta["norm"], store, w, rows, C, H, batch_size=args.batch,
                          support=support_for("train", rows, args.seed), support_mode=meta.get("support_mode", "rows"))
    target = w[:, C:C + H, RESP]
    scales = fit_spread_scales(q, target, quantiles)
    qc = apply_spread_scales(q, quantiles, scales)
    i10, i90 = (int(np.argmin(abs(quantiles - x))) for x in (0.1, 0.9))

    def cover(qq):
        return float(((target >= qq[:, i10]) & (target <= qq[:, i90])).mean())

    fit = {"windows": len(rows), "split": "train", "heldout": True, "seed": args.seed, "shards": str(shards),
           "shards_created": store.manifest["created"], "coverage_80_before": cover(q), "coverage_80_after": cover(qc)}
    print(f"fitted on {len(rows)} held-out-sweep windows in {time.time() - t0:.0f} s; "
          f"10-90% coverage there {fit['coverage_80_before']:.3f} -> {fit['coverage_80_after']:.3f}")
    print("scales:", " ".join(f"{t:g}:{s:.2f}" for t, s in zip(quantiles, scales)))
    print(f"wrote {save_calibration(ckpt, quantiles, scales, {'fitted_on': fit})}")

    run = Path(meta.get("run", ""))
    if (run / "val_set.npz").exists():
        vw, vr = load_eval_set(run / "val_set.npz", store)
        vs = load_eval_support(run / "val_set.npz", store) if k else None
        source = f"{run.name}/val_set.npz"
    else:
        vw, vr = eval_windows(store, 1024, C + H, split="val", clamp_modes=modes, seed=0)
        vs = support_for("val", vr, 0)
        source = "eval_windows(val, n=1024, seed=0)"
    out = {}
    for name, cal in (("before", None), ("after", scales)):
        df, extra = evaluate(model, meta["norm"], store, vw, vr, C, H, batch_size=args.batch,
                             loss_space=meta.get("loss_space", "arcsinh"), calibration=cal, support=vs,
                             support_mode=meta.get("support_mode", "rows"))
        out[name] = df
        h = headline(df, extra["loss"])
        print(f"val ({source}) {name}: " + " ".join(f"{k} {h[k]:.4g}" for k in
                                                   ("cc_crps", "cc_coverage_80", "cc_below_q10", "cc_above_q90")))
    cc = {k: d[d.clamp_mode.isin(["CC", "I0"])] for k, d in out.items()}
    print("\nval by dandiset:")
    print(pd.DataFrame({f"{c} {k}": d.groupby("dandiset_id")[c].mean() for c in ("crps", "coverage_80")
                        for k, d in cc.items()}).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
