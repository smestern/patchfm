# patchfm

Timeseries foundation model for intracellular patch-clamp recordings.

## Setup

```powershell
uv sync                                   # Python 3.12 venv + deps
setx PATCHFM_DATA_ROOT "E:\patchfm_data"  # once; new shells pick it up
```

Raw data, the index, and reports live under `PATCHFM_DATA_ROOT`. If it is unset they go to `./data`, which is git-ignored.

## Pretrained weights

The causal simulator (`patchfm.model.causal.CausalSim`, 25M parameters) is released as GitHub release assets, one
release per model (100 MB each, fp32):

| name | release | what |
|---|---|---|
| `cs_v3g` (default) | [cs_v3g](https://github.com/smestern/patchfm/releases/tag/cs_v3g) | cs_v3e + 80k steps at a fifth of the LR (`configs/causal_v3g.yaml`). Best on recorded steps (.85 vs .82) and less false firing near threshold; level with cs_v3e on unseen cells. |
| `cs_v3e` | [cs_v3e](https://github.com/smestern/patchfm/releases/tag/cs_v3e) | cs_v3d + 80k steps at 1e-4 on all eight dandisets. |

```python
import torch
from patchfm.model.causal import reference_height, largest_current
from patchfm.model.pretrained import pretrained

model = pretrained("cs_v3g", device="cuda")   # downloaded once, cached by torch.hub, hash-checked
# support: [K, 8192, 2] numpy, the cell's other sweeps at 25 kHz, columns (pA, mV); K = 8 as trained
# stim: [L] numpy, the stimulus to simulate (pA, 25 kHz)
ref = reference_height(support, largest_current(stim), 25_000)
volt = model.simulate(torch.as_tensor(stim)[None], torch.as_tensor(support)[None], torch.tensor([ref]))
```

The code and the weights are released under the [MIT license](LICENSE). The weights are trained on the DANDI
dandisets in `configs/dandisets.yaml`. Cite those datasets, and follow their licenses, when you use the weights.

## Phase A: data

Dandisets and their pinned versions are in [configs/dandisets.yaml](configs/dandisets.yaml):

| ID | Contents | Assets | Size |
|---|---|---|---|
| 000008 | Tolias M1 patch-seq (mouse) | 1,328 | 11.9 GB |
| 001776 | Visual-pathway intracellular recordings (marmoset) | 483 | 16.6 GB |
| 000020 | Allen V1 patch-seq (mouse) | 4,435 | 141.9 GB |

```powershell
uv run python scripts/download.py --pilot   # ~30 MB: one file per dandiset
uv run python scripts/download.py           # full ~170 GB (run overnight)
uv run python scripts/download.py --verify-only
uv run python scripts/build_index.py        # -> index/{files,sweeps}.parquet, errors.csv
uv run python scripts/summarize_index.py    # -> reports/phaseA_summary.md + plots
uv run pytest                               # tests run on the real pilot files
```

- **Downloads** go through `dandi download -e skip` and can be resumed. Ctrl+C is safe, and rerunning skips files already on disk. dandi checks each downloaded file's checksum, and verify checks path and size for everything, including files copied in from elsewhere. The default is `skip` rather than `refresh` because `refresh` re-downloads any file whose mtime differs from DANDI's, which is true of every copied file. `--ids 000008` limits the run to one dandiset, and `-J` sets the number of parallel jobs (default 8). dandi has no bandwidth cap, so lowering `-J` only reduces concurrency.
- **Verification** compares each local file's path and size with the published asset list and writes the result to `raw/<id>_verify.csv`.
- **The index** is built with plain h5py (no pynwb), so differences between NWB writers don't break it. It has one row per sweep: clamp mode, stimulus, rate, length, units and conversion as stored, amplifier settings, and stats in the units the file claims. Reruns are incremental, so it can run while a download is still going.
- **QC flags** are in `patchfm.data.qc.flag_sweeps`. They mark sweeps whose stored units contradict physiology, NaN or constant traces, zero-padded aborted sweeps, and unpaired stimuli.

## Phase B: training shards

```powershell
setx PATCHFM_SHARDS_ROOT "J:\patchfm_shards"            # once; fast NVMe storage
uv run python scripts/build_shards.py --ids 000008 000020
uv run python scripts/build_shards.py --ids 001776      # later: rewrites only 001776
uv run python scripts/inspect_shards.py                 # -> <shards>/report.md + plots
```

[configs/shards.yaml](configs/shards.yaml) controls the build: rate, dtype, selection rules and splits. Output goes to `$PATCHFM_SHARDS_ROOT/<version>/`.

- **`data/<id>-NNNNN.npy`**: float16 arrays of shape `[T, 2]`, with column 0 the stimulus and column 1 the response. They hold concatenated sweeps at 25 kHz, stored as `x - median`. The per-sweep offsets (`stim_offset`, `resp_offset`) are float32 values in `sweeps.parquet`, and `ShardStore` adds them back.
- **Units:** CC and I0 sweeps store stimulus in pA and response in mV. VC sweeps store command in mV and response in pA.
- **The stimulus channel is the protocol waveform, measured from the amplifier's holding level.** In CC it doesn't include bias current, which is in the `bias_current` column when recorded (about 60% of CC sweeps). In VC, commands are relative to the holding potential, so the median command is 0 mV.
- **`sweeps.parquet`** has one row per sweep:
  - location in the shards: `shard`, `offset`, `length`
  - IDs: `cell_idx`, `subject_idx`, `dandiset_idx`
  - stimulus: `clamp_mode`, `stim_family`
  - splits: `split`, `heldout_sweep`
  - provenance: original rate and length, trimmed padding, unit fix applied
  - amplifier settings and per-channel stats
- **`cells.parquet`** has one row per cell (one NWB file × electrode). It holds metadata (species, genotype, …) and the cell's contiguous `row_start:row_end` range in `sweeps.parquet`. A cell's sweeps also sit next to each other in a single shard file.
- **`excluded.parquet`** lists every sweep that was dropped, with its reason.
- **`manifest.json`** records the config, dandiset versions, units, counts, and normalization stats (train split, per clamp mode).

**Cell identity:** `split` is assigned per subject (90/5/5 train/val/test, via a stable hash), so val and test cells come from unseen animals. That evaluates conditioning on other sweeps of the same cell. `heldout_sweep` marks 10% of the sweeps in train cells, which evaluates a learned per-cell embedding. `cell_idx` is renumbered whenever a dandiset is added, so save the `cell_uid → cell_idx` map with any model checkpoint.

```python
from patchfm.data.shards import ShardStore
store = ShardStore(r"J:\patchfm_shards\v1_25k_f16")
x = store.sweep(0)                                    # float32 [L, 2], mV/pA
w, rows = store.sample_windows(rng, 32, 25_000, split="train", clamp_modes=["CC"])
w, rows = store.sample_windows(rng, 8, 25_000, same_cell_k=4)   # [8, 4, L, 2], 4 sweeps per cell
```


- **Human checks:** at every eval (`eval_every: 500`, about 8 min with chronos-2):
  - `val/latest.png` shows forecasts for the same val windows each time;
  - `val/step_*.png` keeps every one, so you can flip through them;
  - `progress.png` redraws the curves: loss, CRPS vs persistence, RMSE, grad norm before clipping, spike Γ and the van Rossum and earth mover's shares over the whole horizon and in its first 20 ms (with the count error and the peak shortfall), coverage with its misses per side, LR and throughput.
- **Run directory:**
  - `progress.png`, `val/`, and `train.log` / `history.csv` (both span sessions);
  - `last/` (model, optimizer, scheduler, RNG);
  - `best/` (lowest val loss; EMA weights when `ema_decay` > 0; `cell_embedder.pt` with a cell embedder, `calibration.json` once calibrated);
  - `snapshots/step_*` (model only, every 10k steps);
  - `val_set.npz` (the fixed val windows, and their support windows with `support_sweeps`);
  - `config.yaml`, `run.json` (provenance), `cell_map.parquet` (cell_uid → cell_idx), `tb/`.

### Known dataset quirks (found on pilot files)
- **000008**: data is labelled `volts` / `amperes` with conversion 1.0, but the values are mV / pA. The stimulus is 0.9 s while the response is 1.0 s, and `starting_time` is NaN.
- **000020**: Allen MIES export. CC and VC sweeps are mixed, including test-pulse and seal sweeps (`EXTP*`). Aborted sweeps are zero-filled to the protocol length; for example, one 34 s ramp is 91% padding. `valid_duration_s` excludes this padding.
- **001776**: NWB 2.8 with an `intracellular_recordings` table that supplies `protocol_type` (LP/SP) and `current_amplitude`.
