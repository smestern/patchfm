# patchfm

Timeseries foundation model for intracellular patch-clamp recordings.

## Setup

```powershell
uv sync                                   # Python 3.12 venv + deps
setx PATCHFM_DATA_ROOT "E:\patchfm_data"  # once; new shells pick it up
```

Raw data, the index, and reports live under `PATCHFM_DATA_ROOT`. If it is unset they go to `./data`, which is git-ignored.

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

## Phase C: stim→response model (Chronos-2 fine-tune)

```powershell
uv run python scripts/evaluate.py --model amazon/chronos-2 --norm instance   # zero-shot baseline on val
uv run python scripts/train.py --set model=autogluon/chronos-2-small run_name=smoke max_steps=500
uv run python scripts/train.py --resume --stop-at 08:00         # start or continue the configs/train.yaml run
uv run python scripts/train.py --resume --max-hours 3
uv run python scripts/evaluate.py --model <run>\best --split heldout_sweeps
uv run python scripts/calibrate.py --model <run>\best    # fit post-hoc quantile calibration -> best\calibration.json
uv run tensorboard --logdir $env:PATCHFM_RUNS_ROOT
```

Runs and eval reports go to `PATCHFM_RUNS_ROOT`, which defaults to `<data root>/runs`.

- **Backbone:** [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) is a 120M encoder-only model, Apache-2.0. [autogluon/chronos-2-small](https://huggingface.co/autogluon/chronos-2-small) (28M) is for smoke runs. We call `Chronos2Model.forward` directly from our own loop (`scripts/train.py`), because `Chronos2Pipeline.fit` needs in-memory series.
- **Task:** each window is one Chronos-2 *group* of two rows. The stimulus row is a known covariate, with its future given. The response row is the target. The model forecasts the response over the horizon from the past stimulus and response plus the future stimulus. The default context and horizon are 4096 + 4096 samples (164 + 164 ms). The model returns quantile forecasts.
- **Normalization (`norm`):** Chronos-2 scales each row by its context std. A CC stimulus that is zero before a step gets scale 1e-5, so the step that follows is multiplied by 1e5, and a quiet baseline does the same to the spikes that follow. `norm: fixed` instead normalizes with the manifest's train-split stats per clamp mode and keeps absolute Vm. `norm: anchored` is `fixed` with the response measured from its last context value, so each forecast starts at 0 and the model never sees absolute Vm. With `fixed`, forecasts were pulled toward the train-split mean (-60.8 mV): starting below -61 mV they came out 0.1-0.6 mV too high, above -55 mV too low, already in the first ms, which put quiet traces below the 10% quantile 38% of the time (val coverage 0.69). `norm: instance` is the stock scaling. The norm in use, and with `fixed` the stats themselves, are saved in each checkpoint's `patchfm.json`. A checkpoint keeps its stats when the shards are rebuilt later, and `evaluate.py` uses them. `response_range_mV: [-140, 80]` replaces the CC response's mean/std so that range maps onto [-1, 1] (zero at -30 mV); on chronos-2-small it was 5% worse in CRPS than the manifest's stats (finer mV detail is lost), so it is off by default.
- **Cell context (`support_sweeps`, `support_mode`):** each cell has its own passive properties, which 164 ms of one sweep only hints at, so without help the model learns their average. With `support_sweeps: K`, each example also gets K windows from *other* sweeps of the target's cell (the most stimulus-varied of `support_candidates` draws each; every cell has at least 2 eligible sweeps). The model is never told which cell it is, so this works for new cells too: their own recorded sweeps are the support.
  - `support_mode: embed` (`patchfm.model.cell_embedder`): a small conv net (1.1M parameters) encodes the K windows, averages them into a cell vector, and adds it to every input token of the target response. Its last layer starts at zero, so training starts from the plain model; it trains at `lr × embedder_lr_mult` and is saved as `cell_embedder.pt` beside the checkpoint. On chronos-2-small (4000 steps, K=4) it improved CRPS by 0.059 on val (unseen animals) and 0.046 on held-out sweeps, and subthreshold RMSE by 0.11 mV; with another cell's sweeps it was worse than no embedder, so the gain is cell-specific. It did not change the drift toward about -67 mV, and the early spike metrics were slightly worse.
  - `support_mode: rows` adds the K windows as extra known rows of the Chronos-2 group instead. It didn't help: Chronos-2 mixes rows only at the same time position, and a support sweep isn't time-aligned with the target.
  - Training draws supports with their own rng, so the target windows are the same as without support, and frozen val sets store each window's supports.
- **Spike oversampling (`spike_frac`):** only ~9% of training windows have a spike in the horizon. `spike_frac` of each batch is drawn among windows that do (rejection sampling with the metrics' spike detector), the rest as usual. On chronos-2-small (4000 steps), 0.5 improved early spike Γ by 0.13 and the early peak undershoot by 8 mV but cost ~10% CRPS on windows without spikes, and with the cell embedder it erased the embedder's gain. 0.25 with the embedder was the best combination: against the plain model, CRPS -0.062 on val (better on windows with and without spikes), early Γ +0.08, peak undershoot -4.8 mV, coverage unchanged.
- **c2_ft_v5** (configs/train.yaml): `amazon/chronos-2` from scratch with the cell embedder (`support_sweeps: 4`, `support_mode: embed`) and `spike_frac: 0.25`, on the c2_ft_v4 recipe (fixed norm, linear loss, lr 1e-5, EMA), 20k steps.
- **Loss (`loss_space`):** Chronos-2 computes its quantile loss after an arcsinh. With the CC stats the arcsinh's slope is 0.2 at a +30 mV spike peak and 0.9 at −70 mV, so a mV of error at a peak costs about 4.5× less than at rest. `loss_space: linear` (the default) computes the same loss on the forecasts after the inverse arcsinh. That is mV / std, so it's proportional to the CRPS we report. The model still sees arcsinh'd inputs, as it was pretrained. `arcsinh` is Chronos-2's own loss, which runs before 2026-10-15 used.
- **EMA (`ema_decay`):** at a constant LR, val CRPS of single checkpoints moved by about 10% between evals. With `ema_decay` > 0, an exponential moving average of the weights (0.999 averages about the last 1000 steps) is what the val evals score and what `best/` and `snapshots/` hold; `last/` keeps the raw weights for resuming, with the average in `train_state.pt`. `eval_raw` also logs val loss and CRPS of the raw weights (the dotted lines in `progress.png`). An existing run picks it up with `--resume --set ema_decay=0.999`; the average then starts from that step's weights. The decay warms up as min(decay, (1 + n) / (10 + n)) after n updates, so a fresh run's average doesn't hold on to the zero-shot weights.
- **Precision:** training runs in bf16 autocast, but the patch-embedding and quantile-output layers run in fp32. In bf16 they put 0.3–1 mV steps into forecasts of quiet traces.
- **Memory (Windows):** when VRAM runs out the driver spills into system RAM instead of failing, and steps get about 20× slower. `chronos-2` at 32 windows × 8192 samples needs about 28 GiB, so the config uses a micro-batch of 16 with `grad_accum: 2`. `train.py` warns if peak memory goes above 85%.
- **Evaluation:** a fixed window set is drawn from val, test or held-out sweeps, split evenly across dandisets. Metrics are in mV:
  - quantile CRPS;
  - RMSE of the median, both overall and with spikes masked out;
  - 10–90% coverage, and the share below the 10% and above the 90% quantile (0.1 each when calibrated: both high means the bands are too narrow, one high means the forecast is biased);
  - spike count error and the Kistler coincidence factor Γ (±2 ms) on the median forecast;
  - Γ over the first 20 ms of the horizon (`gamma_early`), and how far the median falls short of the recorded spike peaks there (`peak_err_early`, mV);
  - a persistence baseline.

  `scripts/calibrate.py` fits post-hoc calibration for a checkpoint: each quantile's distance from the median is scaled by a factor that minimizes its pinball loss on held-out sweeps (`patchfm.model.calibration`), stored as `calibration.json` beside the checkpoint and applied by `evaluate.py` unless `--no-calibration`. On c2_ft_v4 it took val coverage from 0.68 to 0.75 and CRPS from 0.889 to 0.879; it can't reach 0.80 because quiet traces miss low while moderately active ones miss high, which one scale per level can't fix.

  Quantile forecasts are per time step. When spike timing is uncertain, even the 90% quantile stays below spike peaks, so over a 164 ms horizon the median has no spikes, and Γ and count error stay poor however good the model is. In the first 20 ms timing still follows from the context, and the early metrics track whether the model forecasts spikes it could know about.

  A spike is an excursion above −20 mV that peaks at least 10 mV higher and ends within 5 ms. Both rules are needed: noise around −20 mV and depolarization block (some cells sit above −20 mV for a whole large step) would otherwise count as spikes.
- **Stopping and resuming:** the run is meant to be trained in sessions. To stop, press Ctrl+C once, create a file named `STOP` in the run dir, or pass `--stop-at HH:MM` / `--max-hours`. Each of these saves `last/` after the current step and exits; pressing Ctrl+C a second time quits without saving. `last/` is also saved every `save_every_minutes` (10), so a crash, a power cut or a closed window loses at most that much. Saves are crash-safe: the new checkpoint is written beside the old one before they're swapped, and resume picks the newest complete copy. `--resume` with no directory continues the config's `run_name`, or starts it if it has no checkpoint yet, so the same command works for every session.
- **Rebuilt shards:** a run's val windows are saved in `val_set.npz` at its first eval, so they don't change when a rebuild adds a dandiset (`eval_windows` splits windows across dandisets). `--resume` refuses if the shards were rebuilt since the run started and lists what changed: the build time, the dandisets and the norm stats. `--allow-shard-change` continues anyway. Training then draws from the new build, while the model keeps its norm stats and val windows, and the change is recorded in `run.json`.
- **Human checks:** at every eval (`eval_every: 500`, about 8 min with chronos-2):
  - `val/latest.png` shows forecasts for the same val windows each time;
  - `val/step_*.png` keeps every one, so you can flip through them;
  - `progress.png` redraws the curves: loss, CRPS vs persistence, RMSE, grad norm before clipping, spike Γ over the whole horizon and in its first 20 ms (with the peak shortfall), coverage with its misses per side, LR and throughput.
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
