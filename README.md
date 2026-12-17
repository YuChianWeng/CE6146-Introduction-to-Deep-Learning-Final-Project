# CE6146 Introduction to Deep Learning — Final Project

## Predicting antibiotic resistance from MALDI-TOF mass spectra (DRIAMS)

### Project goal

Given the MALDI-TOF mass spectrum of a clinical bacterial isolate, predict whether
that isolate is **resistant** or **susceptible** to a given antibiotic.

MALDI-TOF mass spectrometry is already routine in clinical microbiology — it is how
labs identify which species an isolate is, and it takes minutes. Antibiotic
susceptibility testing (AST), by contrast, usually requires culturing the isolate
overnight or longer. If resistance could be called directly from the spectrum that
the lab already acquires for identification, empiric therapy could be narrowed a day
or more earlier. This project asks how far that idea can be pushed with standard
supervised models, and where it breaks down.

### Dataset: DRIAMS

[DRIAMS](https://datadryad.org/dataset/doi:10.5061/dryad.bzkh1899q) (Database of
Resistance Information on Antimicrobials and MALDI-TOF Mass Spectra) is a public
collection of roughly 300,000 mass spectra from clinical isolates, each paired with
antimicrobial susceptibility labels, collected at four Swiss healthcare sites
(DRIAMS-A through DRIAMS-D). The multi-site structure is the interesting part: it
lets us test whether a model trained at one hospital still works at another, with
different instruments, protocols, and patient populations.

**Important caveat about the copy we use.** We work from the Kaggle mirror of DRIAMS,
which keeps only the **binned spectra: 6,000 intensity bins per sample**, plus the
resistance labels. These correspond to DRIAMS's `binned_6000` representation — 3 Da
bins spanning the 2,000–20,000 Da range (18,000 Da / 3 Da = 6,000 bins), with
intensities calibrated to sum to 1. The mirror does **not** include the raw peak
lists or the original unprocessed spectra. Everything downstream therefore inherits
the binning choices made upstream — bin width, intensity normalization, and the mass
range covered. We cannot re-bin at a different resolution, recover exact peak m/z
values, or revisit the preprocessing. Each sample is simply a fixed-length vector of
6,000 numbers ordered by mass, which is convenient for modelling but is a lossy view
of the original measurement.

### Modelling plan

We pursue three plans. Plan 1 is the core deliverable and establishes whether the
task is learnable at all. Plan 2 changes how the labels are used. Plan 3 attacks the
limitation described in the next section head-on. All three share the same splits,
the same input features, and the same metrics, so their numbers are comparable.

#### Plan 1 — Per-antibiotic classifiers: baseline → MLP → 1D CNN

One binary classifier per antibiotic, three model families of increasing capacity:

1. **Logistic regression (baseline).** The 6,000 bins treated as a flat feature
   vector, with L2 regularization. This is the honest floor: any deep model has to
   beat it to justify itself. It is also interpretable — coefficient magnitudes tell
   us which mass regions the signal is coming from.

2. **Multilayer perceptron (MLP).** A few fully connected layers over the same
   6,000-dimensional input, with dropout and batch normalization. Tests whether
   non-linear combinations of bins add anything over a linear decision boundary,
   while still ignoring the fact that neighbouring bins are adjacent in mass.

3. **1D convolutional network (CNN).** Treats the spectrum as a 1D signal and slides
   kernels along the mass axis, so nearby bins are processed together. This is the
   architecturally appropriate choice: peaks occupy several adjacent bins, peak shape
   and local context carry information, and small mass shifts between runs should not
   change the prediction. Pooling gives some tolerance to that shift.

The weakness of this plan is that each drug is learned in isolation. Rare antibiotics
have few labelled isolates, and a per-drug model cannot borrow strength from the
others even though resistance phenotypes are strongly correlated (an isolate
resistant to one β-lactam is often resistant to several).

#### Plan 2 — One shared encoder, many antibiotics (multi-task)

A single encoder over the spectrum feeding a separate output head per antibiotic,
trained on all drugs jointly.

The motivation is label sparsity. DRIAMS labels are *incomplete by design*: a given
isolate was only tested against the panel the clinician ordered, so the label matrix
is mostly missing entries rather than mostly negatives. We handle this with a **masked
loss** — per-sample, the loss is computed only over the antibiotics that were actually
tested, and missing entries contribute no gradient. This is the detail that makes or
breaks the plan; treating missing as susceptible would silently corrupt every head.

What we expect to learn: whether a shared representation helps the data-poor drugs
(the correlated phenotypes act as auxiliary supervision) while costing little on the
data-rich ones. The comparison against Plan 1's per-drug models, drug by drug and
stratified by training-set size, is the result.

A natural extension if time allows: **self-supervised pretraining.** DRIAMS contains
far more spectra than labelled (spectrum, drug) pairs, since every isolate has a
spectrum but only some have AST results for any given drug. A masked-bin
reconstruction or autoencoder objective on the unlabelled spectra could pretrain the
encoder before fine-tuning the heads.

#### Plan 3 — Controlling for the confound: species-aware and site-invariant models

Plans 1 and 2 measure *how well* resistance can be predicted. Plan 3 asks *what the
prediction is actually based on*, and is the plan most directly tied to this
project's main limitation. Three components:

- **A species-only baseline.** Predict resistance from the species label alone,
  ignoring the spectrum entirely — in effect, each species' empirical resistance rate.
  This is the shortcut floor. If our spectral models barely beat it, then most of
  their apparent skill is species identification wearing a trenchcoat, and we should
  say so plainly.
- **Within-species models.** Train and evaluate inside a single abundant species
  (*E. coli*, *S. aureus*, *K. pneumoniae*), where species identity is held constant
  and cannot serve as a cue. This is the hardest setting and the most informative: any
  remaining signal is sub-species — clonal lineage at best, the mechanism at
  improbable best. Performance here is the honest estimate of what the spectrum adds.
- **Site-adversarial training.** Add a head that predicts which DRIAMS site a spectrum
  came from, connected through a gradient-reversal layer, so the encoder is pushed
  toward features that do *not* identify the site. If cross-site transfer improves
  while within-site performance holds, we have evidence the model learned something
  less parochial than local batch effects.

### Evaluation

**Metrics.** Resistance labels are heavily imbalanced for most antibiotics, so we
report AUROC and AUPRC rather than accuracy, with class weighting or resampling
during training, and we fix the splits so every model across all three plans sees
exactly the same data.

**Cross-site generalization test.** Beyond the usual random split, we train on one
DRIAMS site and evaluate on a different one. Within-site performance can be
optimistic: isolates from the same hospital share clonal lineages, batch effects, and
instrument settings, so a model can score well by recognizing the site rather than
the phenotype. The train-on-A/test-on-B result is the number that says whether
anything transferable was learned. We expect it to be meaningfully lower than the
within-site number, and that gap is itself a finding worth reporting. We run this
test for all three plans, since Plan 3 exists partly to close that gap.

### Main limitation: the model learns a correlated signature, not the mechanism

This matters enough to state plainly.

The spectra we have cover 2–20 kDa. That window is dominated by
abundant small proteins — chiefly ribosomal proteins — which is exactly why it works
so well for species identification. But **most proteins that actually cause
antibiotic resistance are larger than this window.** β-lactamases, including
extended-spectrum variants and carbapenemases, are typically around 30–50 kDa.
Efflux pumps, modified penicillin-binding proteins, and aminoglycoside-modifying
enzymes are likewise above the measured range, and many are membrane-bound or
expressed at levels too low to show up against the abundant small-protein background
even if they were in range.

So a classifier that scores well here is almost certainly **not** detecting the
resistance determinant itself. What it can detect is a **correlated signature**:

- **Species and sub-species identity.** Resistance rates differ sharply between
  species, and the spectrum identifies species very reliably. Much of the apparent
  signal may be this.
- **Clonal lineage.** Resistance genes travel with particular successful clones, and
  those clones differ in their small-protein profiles. The model sees the lineage and
  infers the resistance that usually accompanies it.
- **Local epidemiology.** Which clones circulate, and which resistances they carry, is
  specific to a hospital and a time period — which is precisely why cross-site
  evaluation matters.

The practical consequence: a correlation-based predictor can be useful, but it will
fail on exactly the cases where it matters most — a susceptible isolate of a usually
resistant clone, or a resistant isolate that acquired its gene recently and does not
look like the usual carriers. It is a prior, not a measurement, and it should not be
read as evidence that resistance mechanisms are visible in the spectrum. Plan 3 above
exists to measure this effect rather than leave it as a caveat: the species-only
baseline bounds how much of our performance is species identification, the
within-species models strip that cue away entirely, and the within-site/cross-site gap
bounds how much is local epidemiology.

### Planned repository layout

Nothing below exists yet — this is the intended structure as the project is built out.

```
data/          # DRIAMS binned spectra (kept out of version control)
notebooks/     # exploration and result figures
src/           # data loading, models, training, evaluation
results/       # metrics and plots
```

### References

- Weis, C., Cuénod, A., Rieck, B., et al. *Direct antimicrobial resistance prediction
  from clinical MALDI-TOF mass spectra using machine learning.* Nature Medicine 28,
  164–174 (2022).
- DRIAMS dataset: https://datadryad.org/dataset/doi:10.5061/dryad.bzkh1899q
