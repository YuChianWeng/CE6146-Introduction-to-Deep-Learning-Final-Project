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

**Important caveat about the copy we use.** We work from the
[Kaggle mirror of DRIAMS](https://www.kaggle.com/datasets/drscarlat/driams),
which keeps only the **binned spectra: 6,000 intensity bins per sample**, plus the
resistance labels. These correspond to DRIAMS's `binned_6000` representation — 3 Da
bins spanning the 2,000–20,000 Da range (18,000 Da / 3 Da = 6,000 bins).
In the 2015 DRIAMS-A pilot, the sum of the stored intensities ranged from
1.188 to 1.515. The mirror does **not** include the raw peak
lists or the original unprocessed spectra. Everything downstream therefore inherits
the binning choices made upstream — bin width, intensity normalization, and the mass
range covered. We cannot re-bin at a different resolution, recover exact peak m/z
values, or revisit the preprocessing. Each sample is simply a fixed-length vector of
6,000 numbers ordered by mass, which is convenient for modelling but is a lossy view
of the original measurement.

### Modelling plan

Plan 1 is the core deliverable. Plan 2 tests whether sharing information across
antibiotics helps, and Plan 3 examines species and site effects. All three use
Plan 1's label rules, split assignments and metrics. We compare models on the same
eligible observations for each antibiotic and evaluation setting.

#### Plan 1 — Per-antibiotic classifiers: baseline → MLP → 1D CNN

For each antibiotic, how much does the spectrum add beyond species identity?
Do nonlinear models improve on logistic regression, and does any improvement
carry over to another hospital?

**Target and eligibility.** First verify the Kaggle mirror's label encoding,
site and species fields, and available identifiers. For each antibiotic, encode
resistant (`R`) as 1 and susceptible (`S`) as 0. Exclude `I`, missing and
unrecognised results for that drug only. Report exclusion counts by reason.
Include a drug if both classes occur in the training and validation sets. Freeze
the drug list before examining test results. For cross-site comparisons, verify
that the two sites use equivalent test definitions for that drug.

**Data splits.** Assign groups once across all antibiotics, before filtering
labels. Keep all spectra from a patient together when patient IDs are available.
Otherwise group by case or isolate ID and document the risk of repeated patients.
Keep exact duplicate spectra together and check for overlap across partitions.
If the mirror lacks grouping identifiers, flag the split as spectrum-level
and document the risk of related samples appearing in different partitions.

- Split DRIAMS-A groups into 70% training, 15% validation and 15% internal test
  using seed 42. Save the assignments and reuse them across models and runs.
- Reserve DRIAMS-B for external testing. Fit preprocessing and any class weights
  on the training set only. Use validation AUPRC for hyperparameter selection
  and early stopping. Freeze each model before evaluating it on both test sets.

**Model comparisons.** Train each spectral classifier separately per drug on
the same 6,000 bins. Include a species-only reference wherever species metadata
are available.

| Model | Input and method | Question |
| --- | --- | --- |
| Species-only baseline | Training-set resistance rate for each species, falling back to the drug's overall training rate for unseen or missing species | How well does species identity alone predict resistance? |
| Logistic regression | Flat spectrum with L2 regularization | How well does a linear model use the spectrum? |
| MLP | Fully connected layers with dropout and batch normalization | Do nonlinear combinations of bins improve on the linear baseline? |
| 1D CNN | Convolution and pooling along the mass axis | Does modelling neighbouring bins improve on the MLP? |

**Reporting.** For each drug and test site, report class counts, resistance
prevalence, AUPRC (average precision, primary) and AUROC (secondary). Mark
empty or single-class test sets as unevaluable for model comparison and retain their
counts in the results. Run stochastic models with seeds 42, 43 and 44 on the
fixed split. Report the mean and standard deviation across runs. For differences
in mean AUPRC, estimate 95% confidence intervals with 1,000 paired bootstrap
resamples of test groups, using the same groups for each model. Use only
resamples containing both classes and report how many qualified.

Per-drug models cannot share information across antibiotics. Plan 2 tests
whether that matters most for drugs with few labelled examples.

#### Plan 2 — One shared encoder, many antibiotics (multi-task)

A single encoder over the spectrum feeding a separate output head per antibiotic,
trained on all drugs jointly.

The motivation is label sparsity. DRIAMS labels are *incomplete by design*: a given
isolate was only tested against the panel the clinician ordered, so the label matrix
is mostly missing entries rather than mostly negatives. We handle this with a **masked
loss** so only results retained under Plan 1's label rules contribute to the
loss. Treating missing results as susceptible would corrupt every head.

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

- **Species-only comparison.** Reuse Plan 1's species-only baseline to measure
  how much each spectral model improves on species identity alone at each site.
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

Use the protocol in Plan 1 throughout. Compare models within each test site first.
Read AUPRC alongside resistance prevalence, since the precision of a random
ranking depends on how common resistance is. A performance gap between DRIAMS-A
and DRIAMS-B can also reflect differences in species mix, testing practices or
instrument settings. The gap alone cannot identify the cause.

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
read as evidence that resistance mechanisms are visible in the spectrum. Plan 1
compares spectral predictions with a species-only baseline and tests transfer
to another hospital. Plan 3 examines which associations persist within a species
and how sensitive the models are to site differences.

### Run the four-year Plan 1 study

The study uses DRIAMS-A from 2015 through 2018 and reserves DRIAMS-B (2018)
for external evaluation. The prespecified panel contains **ciprofloxacin,
ceftriaxone and gentamicin**. All five metadata tables have exact matches for
these drug columns. Gentamicin excludes the separately recorded high-level test.
The target is each site's recorded R/S call. The mirror does not establish
identical laboratory breakpoints across years and sites.

Run these commands from the repository root in PowerShell. Skip environment
creation if the pilot environment is already installed. The neural models
automatically use CUDA when available. CPU execution also works.

```powershell
uv venv .venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.fetch_study
.\.venv\Scripts\python.exe -m src.prepare
.\.venv\Scripts\python.exe -m src.study
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Allow about 11 GB for the cached Kaggle ZIP ranges and the memory-mapped
float32 matrix under `data/study`. Re-running the download skips completed
blocks. Preparation validates the archive checksums and bin order and resumes
from the last complete batch. To overlap preparation with the download,
run `python -m src.prepare --wait` after the metadata blocks have arrived.

| Site | Year | Metadata records | Matched spectra |
| --- | ---: | ---: | ---: |
| A | 2015 | 3,198 | 3,198 |
| A | 2016 | 34,868 | 34,868 |
| A | 2017 | 43,122 | 43,122 |
| A | 2018 | 30,069 | 30,069 |
| B | 2018 | 5,897 | 2,386 |

We join on spectrum code within site and year. The 3,511 unmatched B records
have no binned spectrum in this mirror, which limits the external comparison.
We group all A years by the supplied patient IDs and link exact duplicate
spectra. The 2015 groups retain their pilot assignments. We split the remaining
groups 70/15/15 with seed 42. No supplied patient IDs recur across years, so we
cannot verify that returning patients have the same identifier. Site B has
no patient IDs. Its bootstrap groups are unique spectra, which can understate
uncertainty if patients contributed multiple distinct spectra.

For each drug, training data determine bin means, standard deviations and class
weights. Validation average precision selects logistic regression's C from
0.001, 0.01 and 0.1 and the best neural checkpoint within 20 epochs, with
early stopping after four epochs without improvement. Only after all three
drugs have frozen predictions does the study score either test partition.

The `results/study` directory contains the split manifest, protocol, per-drug
validation choices and cached predictions. `summary.csv` reports held-out
performance and differences from logistic regression. `metrics.json` includes
exclusion counts, per-seed scores, all six paired model comparisons and the
number of valid bootstrap draws. Re-running the study uses cached predictions
when the inputs, training code and protocol match.

#### Held-out results

The split assigned 78,222 spectra to training, 16,523 to validation, 16,512 to
internal testing and 2,386 to external testing before filtering drug labels.
The audit found no overlap in the 45,110 supplied A patient IDs or in the
113,642 unique spectral vectors across partitions. All four years contributed
training examples for each drug.

Each model cell gives **average precision / AUROC**. Neural scores are means
over three runs. R/N counts resistant spectra among those with R or S labels.

| Antibiotic | Site | R/N | Species only | Logistic | MLP | 1D CNN |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ciprofloxacin | A | 1,134/4,798 | 0.502 / 0.790 | 0.651 / 0.834 | 0.725 / 0.857 | 0.595 / 0.812 |
| Ciprofloxacin | B | 302/1,982 | 0.369 / 0.774 | 0.468 / 0.794 | 0.551 / 0.817 | 0.397 / 0.725 |
| Ceftriaxone | A | 1,179/4,250 | 0.610 / 0.800 | 0.754 / 0.861 | 0.782 / 0.870 | 0.706 / 0.833 |
| Ceftriaxone | B | 112/1,082 | 0.184 / 0.646 | 0.160 / 0.671 | 0.189 / 0.708 | 0.238 / 0.749 |
| Gentamicin | A | 392/1,734 | 0.454 / 0.816 | 0.731 / 0.898 | 0.746 / 0.900 | 0.661 / 0.876 |
| Gentamicin | B | 130/1,544 | 0.292 / 0.760 | 0.213 / 0.743 | 0.285 / 0.782 | 0.332 / 0.704 |

The MLP had the highest average precision for all three drugs at A. Its
advantage over logistic regression was clearest for ciprofloxacin, with a
paired difference of +0.074 (95% CI +0.048 to +0.100) at A and +0.083
(+0.050 to +0.115) at B.

At B, the CNN had the highest average precision for ceftriaxone and
gentamicin. Its differences from the species-only baseline were uncertain
for both drugs (95% CIs −0.002 to +0.116 and −0.011 to +0.094, respectively).
Resistance prevalence was lower at B for all three drugs. These comparisons
cannot isolate a site effect from the change in prevalence or case mix.
All 1,000 paired resamples per drug and site contained both classes. Intervals
are pointwise and conditional on the fitted models.

The reported run used Python 3.12.15, NumPy 2.5.5, scikit-learn 1.10.0 and
PyTorch 2.11.0+cu128 on an RTX 4070 SUPER. All 96 per-run AP and AUROC
values were independently recomputed from the archive labels and saved scores.

### Run the Plan 1 pilot

The pilot compares all four models for one antibiotic in one DRIAMS-A year.
It defaults to ciprofloxacin in 2015, the drug with the most R/S observations
in that year. It uses the patient IDs in `2015_strat.csv`. Run these commands
from the repository root in PowerShell with Python 3.13 and uv.

```powershell
uv venv .venv --python 3.13
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/fetch_pilot.py
.\.venv\Scripts\python.exe -m src.pilot
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The downloader uses HTTP ranges to retrieve the 2015 DRIAMS-A spectra and
metadata into `data/pilot` (about 515 MB on disk). It checks existing files
against the archive before skipping them. If you already have the mirror,
pass `--root` pointing to the folder containing `DRIAMS-A` and skip the download.
For another drug, use its exact column name with `--drug` and a separate
`--out` directory. The default outputs are `results/pilot/splits.csv` and
`results/pilot/validation.json`. Data and generated results are ignored by Git.

#### Initial validation results

The 3,198 spectra formed 1,711 patient groups. After label filtering, 563 spectra
were available for training and 110 for validation, including 23 resistant cases
(20.9%). We standardized each bin using the training set, weighted the classes
in the spectral models and selected regularization and stopping epochs by
validation average precision. Neural results show mean ± sample standard deviation
across seeds 42, 43 and 44.

| Model | Validation average precision | Validation AUROC |
| --- | ---: | ---: |
| Species only | 0.509 | 0.805 |
| Logistic regression | 0.684 | 0.772 |
| MLP | 0.701 ± 0.016 | 0.760 ± 0.006 |
| 1D CNN | 0.556 ± 0.033 | 0.771 ± 0.008 |

The MLP led logistic regression by 0.018 in average precision, while the
species-only baseline had the highest AUROC. The small validation set also
guided model selection, so this run cannot establish a generalization advantage.
The pilot leaves both test sets unscored. See the four-year study above for
the held-out evaluation protocol.

### References

- Weis, C., Cuénod, A., Rieck, B., et al. *Direct antimicrobial resistance prediction
  from clinical MALDI-TOF mass spectra using machine learning.* Nature Medicine 28,
  164–174 (2022).
- DRIAMS dataset: https://datadryad.org/dataset/doi:10.5061/dryad.bzkh1899q
