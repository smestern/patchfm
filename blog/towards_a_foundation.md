### Towards a Foundation model of Single Cell Electrophysiology

Foundation models of single cells are all the rage these days. Most work has focused on genomic. metabolic, or other similar modalites. More recent foundation models in neuroscience look at more mesoscopic measures (fMRI, eeg, and the ilk). 
Here I wanted try my hand at creating a foundation model of single cell electrophysiology. That is, we will model how a cell (neurons) integrate incoming stimulus, compute, and output. 

Neuroscientists study single neurons with patch clamp: a glass pipette sealed onto the cell injects current and records its voltage. Inject enough current and the cell fires action potentials, the brief spikes it uses to signal. Here we will be using open neuron science data from the DANDI data repo (see below).

Try a demo here: https://patchfm-web-production.up.railway.app/

## Problem No. 1 The spikes: 

Action potentials (or spikes as i'll call them) are a fundamental measure of neuron communicaiton. In essensence, they are a brief intense depolarization of the neuron membrane potential, reflecting a charge travelling down an axon. Under normal circumstancees, when a spike arrives at the synaptic terminal the depolarizaiton drives the opening of calcium channels and induces synaptic transmission. So spiking is reflective of how and when a neuron decides to communicate. When you hear Neuroscientists talk about spikes at a network level, its referring to these guys (just measured extracellularly), they are critical units of neuronal function.

Anyone who has tried to fit a single neuron model before knows that spikes are a nightmare for optimization. They are brief but huge deviations. Trying to fit spikes via typical time series error measures like MSE, MAE, and medians results in a huge headache. If the model misplaces a spike by a half a millisecond, it results in a huge error term, even though real cells may jitter their spikes by just as much. 

![alt text](figures/problem_repeats.png)

I intially tried a quantile model (Chronos-3), however such a model simply produced smears instead of spike, as the model regresses towards a median. Fitting to chunks also produced wonky inconsistent spiking, since the model would decide on things like spike timing and height for each chunk at once.

![](figures/problems_chunked.png)

To overcome this I built a patched casual model that steps forwared 1.28 ms at a time with heavy attention on the earlier steps. This allows the model to keep spike timing and height realistic. Overweighting the spikes as a loss did fix some of the problems, but I found the model spikes too much in this case.

## Problem No. 2 The cells:

Every cell is unique, this principle applies to neuron electrophysiology just as much as the genomic field. How a neuron responds greatly depends on its shape, connections, what kind of ion channels it has, what the local milleu is doing, and more. Broadly speaking, Allen Inst's work on MET types: https://pmc.ncbi.nlm.nih.gov/articles/PMC9342916/ Captures the huge diversity of neural responses. 

Different cell types show different responses:
![](figures/problem_cells.png)

I intially tried fitting a universal model without any cell type information. This performed very poorly, since the model couldn't decide how to firing and rapidly switched between phenotypes. I opted to embedd the cells other recordings, and supply that as a vector to the model. This allowed the model to 

## The model