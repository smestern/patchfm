# Outline: Towards a Foundation Model of Single Cell Electrophysiology

Readers: neuroscientists who know patch clamp, and ML readers who know transformers but not spikes.
Model presented: cs_v3e (final, 80k steps), the same as the network figures. Numbers below are cs_v3e's unless named otherwise.

---

## 1. Intro: why a foundation model for electrophysiology

- Single-cell foundation models so far are genomic, transcriptomic or metabolic. What a cell *does* electrically is missing.
- The goal: show the model a few recordings of a cell, then ask how that cell answers any current you like, simulated end to end from rest.
- There is plenty of open data for this on DANDI: 8 dandisets, 8,055 cells, 449,857 current-clamp sweeps, 365 h (current clamp only; the store also keeps 15k voltage-clamp sweeps, unused).
- **Fig A (new): the data.**
  - Hours and cells per dandiset.
  - One example sweep of each stimulus kind: step, pulse, ramp, noise, chirp.

## 2. Why spikes are hard to fit

- **A spike is brief and rare.** It lasts about 1 ms, and most samples are below threshold. A loss averaged over samples barely notices spikes.
- **The average of spikes is not a spike.**
  - Give the same cell the same step twice and it fires at different times.
  - Mean, MSE or quantile predictions smear spikes into bumps. Our first Chronos quantile head and the CRPS loss both did this.
  - Spike timing is a distribution: draw samples, don't average them.
  - **Fig B (new, real data): repeats.** One cell's repeated sweeps at the same current, overlaid, with their mean below. It shows the trial-to-trial jitter and the smeared average.
- **Firing is a decision near threshold.**
  - In any one 1.28 ms patch a spike is unlikely, so a model can hesitate and sit depolarised without firing.
  - Weighting the loss toward spikes looks like the fix but biases the model: cs_v1 fired twice too often.
  - The rule: loss weights may depend on the inputs, never on the target.
- **Errors compound over a whole sweep.**
  - Trained on the recorded past but run on its own output, the model drifts.
  - The fix: noise on the history during training (as in GameNGen), plus a little noise (0.1) at inference.
- **Rhythm and spike height need a continuous past.**
  - Forecasting in 164 ms chunks re-decided spike timing and height at every chunk.
  - Chunked (v6): heights jump 7.6 mV between chunks, against 0.5 mV in the recordings; rhythm cv .29, against .04 recorded.
  - Going patch by patch fixed it: rhythm cv .04.
  - **Fig C: before/after (redraw).** The same sweep simulated by the chunked model and by CausalSim, redrawn in the blog style. Starting points: `encoder_looks_again_whole_sweeps.png` and `c2_flow_v5_whole_sweeps_self_fed.png` in `F:\runs\eval`.

## 3. Why cell identity matters

- The same current drives a fast-spiking interneuron, an adapting pyramidal cell and a late-firing cell to completely different responses. The stimulus alone can't predict the voltage.
- Cell types are a continuum, and labels are missing or inconsistent across datasets. So identity comes from the cell's own other sweeps, read in context, like few-shot prompting.
- A per-sweep latent went unused (0.14 nats). With the history and the cell's other sweeps in view, the model already knows the cell.
- **Fig D (new, real data):** the same step given to 3–4 recorded cells, recordings only. It poses the problem before the model appears.
- Arch Fig 4 in section 4 is the answer.

## 4. The model

- **Arch Fig 1, overview:** stimulus + the cell's other sweeps → cell memory → causal transformer → flow head → the new patch is fed back in.
- **Arch Fig 2, tokens:**
  - Patches of 32 samples (1.28 ms).
  - Token t holds stimulus patch t and voltage patch t−1.
  - A sliding context of 1,024 tokens (1.3 s).
- **Arch Fig 3, flow head:**
  - Noise becomes a patch over 16 Heun steps.
  - Draws agree on quiet patches and spread on spike edges.
  - Ties back to "draw, don't average".
- **Arch Fig 4, identity from the other sweeps:**
  - The same stimulus, with each cell's own other sweeps, against its recordings.
  - The stimulus is identical across the four cells and simulations start from nothing, so the other sweeps are the only input that differs: this already is the swap (said in the subtitle, no extra panel).
- **Arch Fig 5, the model in detail (for ML readers):** support encoder (convolutions, encoder, memory and cell vector, reference height), how token t is built, one transformer block expanded (causal self-attention, cross-attention to the memory, feed-forward, x 8), the flow head inside (condition, adaLN velocity network, 16 Heun steps, asinh-coded change from the anchor), and training against simulating. Could go in an appendix or a collapsible section.
- Facts to state:
  - 25M parameters (support encoder 2.2M, 8 blocks 18.9M, flow head 3.8M).
  - Trained on a single 8 GB GPU (RTX 4060).
  - Spike height is scaled to a reference height taken from the cell's other sweeps.

## 5. What it can do

- **Whole sweeps from rest, on held-out cells:** on 72 sweeps of 18 validation cells (the test kit uses validation cells, not the test split; say "validation cells" in captions), step score .81–.83 and spike-count corr .95–.97 (three seeds); cells never seen in training .77.
  - **Fig E0 (done, `results_whole.png`):** whole steps from rest for all 18 validation cells, one each (the third of its four test currents, by rule), recorded above one simulation, with both draws' spike counts. Shows the misses too: 469 fires through where the cell goes into block, 603 over-fires, 6239's two draws differ (28 and 6 against 10).
- **Realistic spikes:** spike-height sd 3.6–4.0 mV against 2.3 recorded, the closest of any run; heights jump 1.6 mV between windows, against 7.6 for the chunked model.
- **One model for every stimulus kind:**
  - steps, ramps, noise, chirps, and steps that switch mid-sweep;
  - the response follows the switch: firing speeds up in 94% of cells when the step goes up, and slows in 94% when it goes down;
  - firing stops when the stimulus ends.
- **Fig E (new): gallery.** Simulated against recorded, one sweep per kind, with the 10–90% band. `draw_sims` in `scripts/train_causal.py` already draws this layout; restyle it.
- **Fig F (done, `results_counts.png`): spike counts.** Scatter of simulated against recorded per sweep: 72 sweeps, 6 simulations each (3 seeds × 2), r .96, mean error 4.1 spikes per simulation; 72 sweeps of 18 other validation cells, 2 simulations each, r .87, mean error 3.0. Below, f–I curves for all 18 cells. Over-firing at mid currents in some 000008 cells (469, 603) and in 000020 cell 3351 is visible; one unused-cell sweep fires ~35 where the cell fired none.
- **Fig G (new):** an example of a stimulus switch.

## 6. Wiring cells into networks

- Synaptic current comes from ODE synapses (AMPA, NMDA, GABA); voltage comes from the model. Each node is a recorded cell.
- The motifs behave as expected:
  - a chain;
  - E–I feedback halves E's firing;
  - an excitatory ring reverberates;
  - winner-take-all among fast-spiking cells;
  - plus a balanced E/I network of 800 nodes.
- Existing figures: `network_motifs.png`; `traces_chain.png`, `traces_ei_pair.png`, `traces_ring.png`, `traces_trio.png`; `network_balanced.png`; `traces_balanced.png`.
- Be honest about speed: about 21 s of wall time per simulated second, almost independent of the number of cells.

## 7. What didn't work

A short table, useful to anyone trying the same:

| tried | what happened |
|---|---|
| quantile / CRPS head | smeared spikes |
| EMD loss | worked well on the earlier chunked model; untested on the causal one, since the underlying model changed |
| spike-weighted loss | fired too often |
| per-sweep latent | went unused |
| bigger model (60M) | lower val loss, worse simulations (.68 against .76) |
| 5 ms patches | worse |
| own-output training, chunked forecasts | scrambled rhythm |

The lesson: validation loss is not simulation quality. Judge a model by whole sweeps from rest.

## 8. Data hygiene

- Recording noise dominates the loss: broadband noise in 001746, 50 Hz hum in 001281. Smoothing the voltage halves both losses.
  - 001746's median sweep is as clean as any (29 µV sample to sample), but a tenth of its sweeps carry 0.5–1.2 mV; with 17% of the val windows it takes 62% of the loss. 001281 is noisy throughout (median 91 µV, against 8–26 µV elsewhere).
- Cells with hum were dropped whole, not filtered, so the model doesn't learn the hum: 205 cells, 7,106 sweeps, about 6 h.
- **Fig H (done, `hygiene.png`):** 100 ms at rest for a clean sweep, a dropped hum cell and a noisy 001746 sweep (its 90th percentile, labelled so); noise across sweeps by dataset; cs_v3e's val loss by dataset.

## 9. Limitations and next steps

- Reluctance near threshold: ramps, and mild Poisson drive in networks.
- Sag is too small. On hyperpolarizing steps of 74 human validation cells (000636, 001281) the drop is right (r .98, about 1 mV off) but sag regresses to the middle: where the cell's sag ratio is above 0.25, median .37 recorded against .16 simulated (r .35 overall). Rebound spikes come at the right rate (15% of 000636 sweeps, recorded and simulated).
  - **Fig I (done, `sag.png`):** cell 6006 (sag .38 recorded, .30 simulated, rebound spike matched), with scatters of deflection and sag ratio.
- Over-firing on noise since the second batch of data; the data mix still needs balancing.
- Exact spike timing isn't the goal, but the *distribution* of timings should be checked.
- Next: more dandisets, other stimulus families, voltage clamp, faster sampling.
- Model choice: cs_v3e, for its more realistic spikes, although cs_v3d scores slightly higher on unused cells (.78 against .77).
- Whether the EMD loss helps the causal model is still open.

## 10. Code and data

- Repository link, the 8 DANDI ids with their citations, and how to run a simulation.

---

## Figure inventory

| fig | status | source |
|---|---|---|
| A data overview | done: `data_overview.png` | `make_data_figure.py` |
| B repeats / smeared mean | done: `problem_repeats.png` | `make_problem_figures.py` |
| C chunked vs patch by patch | done: `problem_chunked.png` | `make_problem_figures.py` |
| D same step, different cells | done: `problem_cells.png` | `make_problem_figures.py` |
| Arch 1–4 | done: `arch_overview/tokens/flow/support.png` | `make_arch_figures.py` |
| Arch 5 model in detail | done: `arch_detail.png` | `make_arch_figures.py` |
| E0 whole steps, 18 cells | done: `results_whole.png` | `make_results_figures.py` |
| E kinds gallery | done: `results_kinds.png` | `make_results_figures.py` |
| F spike counts / f–I | done: `results_counts.png` | `make_results_figures.py` |
| G switch | done: `results_switch.png` | `make_results_figures.py` |
| networks ×7 | exist | `blog/figures/` |
| H noise and val loss by dataset | done: `hygiene.png` | `make_hygiene_figure.py` |
| I sag (limitations) | done: `sag.png` | `make_sag_figure.py`; sims `F:\runs\causal_pilot\blog_sag` |
