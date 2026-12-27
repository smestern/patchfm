# Towards a Foundation Model of Single Cell Electrophysiology

Foundation models of single cells are all the rage these days. Most work has focused on genomic, metabolic, or other similar modalities. More recent foundation models in neuroscience look at more mesoscopic measures (fMRI, EEG, and their ilk).
Here I wanted to try my hand at creating a foundation model of single cell electrophysiology. That is, we will model how a cell (a neuron) integrates incoming stimuli, computes, and outputs.

Neuroscientists study single neurons with patch clamp: a glass pipette sealed onto the cell injects current and records its voltage. Inject enough current and the cell fires action potentials, the brief spikes it uses to signal. Here we will be using open neuroscience data from the DANDI archive (see below).

Try a demo here: [patchfm.smestern.com](https://patchfm.smestern.com/)

## Problem No. 1: The spikes

Action potentials (or spikes, as I'll call them) are a fundamental measure of neuron communication. In essence, they are a brief, intense depolarization of the neuron's membrane potential, reflecting a charge travelling down an axon. Under normal circumstances, when a spike arrives at the synaptic terminal, the depolarization drives the opening of calcium channels and induces synaptic transmission. So spiking reflects how and when a neuron decides to communicate. When you hear neuroscientists talk about spikes at a network level, they're referring to these guys (just measured extracellularly). They are critical units of neuronal function.

Anyone who has tried to fit a single neuron model before knows that spikes are a nightmare for optimization. They are brief but huge deviations. Trying to fit spikes with typical time series error measures like MSE, MAE, and medians results in a huge headache. If the model misplaces a spike by half a millisecond, it results in a huge error term, even though real cells may jitter their spikes by just as much.

![alt text](figures/problem_repeats.png)

I initially tried a quantile model (Chronos-2). However, such a model simply produced smears instead of spikes, as the model regresses towards a median. Fitting in chunks also produced wonky, inconsistent spiking, since the model would decide things like spike timing and height for each chunk at once.

![](figures/problem_chunked.png)

To overcome this, I built a patched causal model that steps forward 1.28 ms at a time, with attention on all the earlier steps. This allows the model to keep spike timing and height realistic. Overweighting the spikes in the loss did fix some of the problems, but I found the model spiked too much in this case.

## Problem No. 2: The cells

Every cell is unique. This principle applies to neuron electrophysiology just as much as the genomic field. How a neuron responds greatly depends on its shape, connections, what kind of ion channels it has, what the local milieu is doing, and more. Broadly speaking, the Allen Institute's work on [MET types](https://pmc.ncbi.nlm.nih.gov/articles/PMC9342916/) captures the huge diversity of neural responses.

Different cell types show different responses:
![](figures/problem_cells.png)

I initially tried fitting a universal model without any cell type information. This performed very poorly, since the model couldn't decide how to fire and rapidly switched between phenotypes. I opted to encode the cell's other recordings and supply them to the model. This allowed the model to learn passive and suprathreshold properties, and respond in a cell-type specific manner.

## The model

Overview:
Our overall model takes in the known stimulus and the cell's other sweeps. This data is passed to the causal transformer, and then the flow head. Data is simulated one step at a time.
![alt text](figures/arch_overview.png)

For the ML folks, here is everything in one place:
![alt text](figures/arch_detail.png)

Each token is the stimulus for patch t and the voltage from patch t-1. From here, the model draws the voltage for t.
![alt text](figures/arch_tokens.png)

Now we use a Heun flow head to turn noise into a voltage patch. This means the model draws each patch instead of predicting it, which prevents the model from averaging towards the mean and creating smeared spikes.
![alt text](figures/arch_flow.png)

As noted above, the cell's other sweeps are fed into the model to give it information on the cell's identity. If we swap these sweeps, we can see the model start to change how it responds.
![alt text](figures/arch_support.png)

The model is small by today's standards (25M parameters), and the whole thing was trained on my home GPU.

## What can it do?

The idea with this foundation model is that it can be dropped in in place of other ODE-like models (think Hodgkin-Huxley or AdEx). It's fairly good at creating whole sweeps from rest. The spike height and timing are close. Below is an example of a variety of cells that were held out from training (validation cells). To keep myself honest, I didn't pick the nicest sweeps. Each cell gets the same sweep by rule (the third of its four test currents).

![alt text](figures/results_whole.png)

Most of these look close: the firing rate, the adaptation, even how the voltage relaxes after the step. Not all of them, though. Cell 469 goes into depolarization block in the recording but keeps firing in the simulation, and cell 603 fires too much. Across all 72 test sweeps of these 18 cells, the simulated and recorded spike counts correlate at r = .96 (three seeds). On 18 other validation cells, outside the set I used to compare models, the correlation is .87. So there is some optimism baked into the first number, but not a lot.

The spikes themselves look realistic too. Spike heights vary a bit more than in the recordings (an sd of 3.6 to 4.0 mV, against 2.3 mV), but they no longer jump around the way they did in the chunked model.

Notably, the model was trained on a variety of stimuli, so it's fairly good at predicting things ranging from square pulses to noise input:
![alt text](figures/results_kinds.png)

The ramp is the weak spot here. The cell fires six spikes near the top of the ramp, and the simulation fires none in this draw (four in the other). More on that below.

Since the model runs patch by patch, it should also follow a stimulus that changes partway through. To test this, I gave the cells steps that switch current halfway, a stimulus none of them was ever recorded with. When the step goes up, firing speeds up in 17 of 18 cells. When it goes down, firing slows in 17 of 18. And once the stimulus ends, the simulated cells stop firing, as they should.
![alt text](figures/results_switch.png)

As an example, I created a small demo site where you can draw an arbitrary stimulus and have it fed to the model. This can be found here: [patchfm.smestern.com](https://patchfm.smestern.com/)

Overall, the spiking seems to be performing well. Spike counts track the recordings across currents, with a mean error of about 4 spikes per sweep. Moreover, the model captures things like adaptation with ease, and depolarization block in some cells (though, as above, not all). Looking at the f-I curves below, the misses are mostly over-firing at middle currents in a few cells.
![alt text](figures/results_counts.png)

### Wiring the cells into a network

I thought it would be interesting to wire the neurons to each other in a network. Here, I used simple ODE synapses for AMPA, NMDA, and GABA currents, and detected spikes from the simulated voltage. Each node is a recorded cell, simulated by the model. I was initially worried that this might not perform well, since the model was trained on a dataset mostly consisting of artificial stimuli (e.g. square pulses), but there is a bit of noise stimulus in the training data. In the end, the network performs quite well.

For example, a simple network with an inhibitory cell synapsing onto an excitatory cell. The inhibitory feedback roughly halves the excitatory cell's firing:
![alt text](figures/traces_ei_pair.png)

An excitatory ring model that excites itself into self-sustaining firing:
![alt text](figures/traces_ring.png)

And a large(ish) network model of 800 neurons:
![alt text](figures/traces_balanced.png)

## Limitations and what failed

I have to be honest. The simulations are slow. Much, much slower than simply using a LIF or AdEx model. For the network model, the simulations take about 21 s of wall time per 1 s of simulation. The upside is that this barely changes with the number of cells, since they're all batched on the GPU together.

Next, the model is reluctant near threshold. It struggles with ramps (as above), and in networks it tends to stay quiet under mild Poisson drive, where a real cell would fire now and then. In contrast, it over-fires on noise stimuli, which started when I added the second batch of datasets. My guess is that both come down to the data mix (most of the data is steps and short pulses), and the dataset still needs balancing.

The model also gets sag wrong. On hyperpolarizing steps in human cells, it gets how far the voltage drops almost exactly (r = .98). But where a cell has a lot of sag, the model gives it about half (a median sag ratio of .16, against .37 recorded). In other words, it seemingly regresses towards an average sag rather than reading it from the cell.
![alt text](figures/sag.png)

Data hygiene matters more than I expected. Recording noise can't be predicted, so the noisiest recordings take a big share of the loss. One dataset (001746) has about a tenth of its sweeps with very loud noise, and it takes 62% of the validation loss with only 17% of the data. Cells with mains hum I dropped entirely (205 cells, about 6 hours), rather than filtering them, so the model wouldn't learn the hum.
![alt text](figures/hygiene.png)

Lastly, exact spike timing was never the goal, since real cells jitter. But the *distribution* of spike timings should match the cell's, and I haven't checked that properly yet.

On the way I tried several techniques that didn't work:

| tried | what happened |
|---|---|
| quantile / CRPS head | smeared spikes |
| EMD loss | worked well on the earlier chunked model; untested on the causal one, since the underlying model changed |
| spike-weighted loss | fired too often |
| per-sweep latent | went unused |
| bigger model (60M) | lower val loss, worse simulations (.68 against .76) |
| 5 ms patches | worse |
| own-output training, chunked forecasts | scrambled rhythm |

If there's one lesson here, it's that validation loss is not simulation quality. The bigger model is the clearest case: better on the loss, worse at actually simulating cells. In the end, the only test I trust is simulating whole sweeps from rest and comparing them to the recordings.

## Next

Ideally, we use more datasets. There are several more dandisets across several different species, and other stimulus families I haven't touched. The store also holds about 15k voltage clamp sweeps that the model never sees. Teaching it voltage clamp too would be a neat test of whether it has learned the cell, or just learned current clamp.

Potentially, a larger context model could help too. Right now the model sees 1.3 s at a time, which is fine for most steps but short for long protocols. This current iteration was limited by my home GPU (4060). Faster sampling would help with the speed problem as well.

There are also some open questions. Does the EMD loss help the causal model, like it did the chunked one? And does balancing the data mix fix the ramps and the over-firing on noise? 

## Code and data

The model is trained on open data from the DANDI archive: 8 dandisets, 8,055 cells, and about 450,000 current clamp sweeps (365 hours of recording).
![alt text](figures/data_overview.png)

- [000008](https://dandiarchive.org/dandiset/000008): mouse motor cortex
- [000020](https://dandiarchive.org/dandiset/000020): mouse visual cortex
- [000636](https://dandiarchive.org/dandiset/000636): human interneurons
- [001065](https://dandiarchive.org/dandiset/001065): macaque layer 5 ET neurons
- [001281](https://dandiarchive.org/dandiset/001281): human supragranular pyramidal cells
- [001746](https://dandiarchive.org/dandiset/001746): macaque anterior insula
- [001776](https://dandiarchive.org/dandiset/001776): visual cortical pathways
- [001893](https://dandiarchive.org/dandiset/001893): mouse locus coeruleus

Code: <!-- repository link here -->
