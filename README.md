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

We compare three model families of increasing capacity on the same splits, same
features, and same metrics:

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

**Evaluation.** Resistance labels are heavily imbalanced for most antibiotics, so we
report AUROC and AUPRC rather than accuracy, with class weighting or resampling
during training, and we fix the splits so all three models see exactly the same data.

**Cross-site generalization test.** Beyond the usual random split, we train on one
DRIAMS site and evaluate on a different one. Within-site performance can be
optimistic: isolates from the same hospital share clonal lineages, batch effects, and
instrument settings, so a model can score well by recognizing the site rather than
the phenotype. The train-on-A/test-on-B result is the number that says whether
anything transferable was learned. We expect it to be meaningfully lower than the
within-site number, and that gap is itself a finding worth reporting.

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
read as evidence that resistance mechanisms are visible in the spectrum. We treat the
within-site/cross-site gap and the species-level breakdown as the main diagnostics
for how much of our performance is this effect.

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
