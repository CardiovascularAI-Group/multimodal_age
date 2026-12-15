# Multimodal AI-age and mortality analyses

Code for the multimodal (angiogram/echocardiogram/ECG) AI-estimated age and
mortality analyses described in the manuscript.

## Setup

Set the `AGING_DATA_ROOT` environment variable to the local directory
containing the source data, laid out with the same subfolder structure the
code expects (`Multimodal_Age/...`):

```
export AGING_DATA_ROOT=/path/to/your/data
```

Each script/notebook loads a local `config` module (Python) or sources
`config.R` (R) to build file paths from this root.

`age_gap_mortality_models.R` sources `config.R` and
`age_gap_mortality_models_functions.R` by relative path, so it assumes the
R working directory is `mortality_analyses/` when the script is run (e.g.
open the script from that folder in RStudio, or `setwd("mortality_analyses")`
beforehand).

Note: this repository does not include patient data or the cohort-building
step, and running the pipeline requires access to the original
institutional data source. The code is provided so the analysis logic can
be inspected and verified independently of data access. Each script/
notebook below expects the relevant per-modality/cohort CSVs to already
exist under `AGING_DATA_ROOT`.

## Repository structure

1. **`age_analyses/`** -- age-estimation performance.
   - `age_estimation_figures.ipynb`: age scatterplots and Bland-Altman plots,
     AUC at different age cutoffs, demographic/clinical subgroup sensitivity
     analyses, cross-modality scatterplots, and patient selection for the
     GRADCAM/saliency-map figures. `age_estimation_figures.py` is a plain-script version of `age_estimation_figures.ipynb`.
   - `delong_auc_ci.py`: DeLong method for AUC confidence intervals.
     Adapted from third-party code
     ([yandexdataschool/roc_comparison](https://github.com/yandexdataschool/roc_comparison),
     MIT License, itself adapted from
     [Netflix/vmaf](https://github.com/Netflix/vmaf/), BSD-2-Clause-Patent
     License); attribution and license notices are in the file header.
   - `bootstrap_regression_ci.py`: bootstrap confidence intervals for RMSE,
     MAE, and Pearson correlation.
2. **`mortality_analyses/`** -- survival/mortality analyses (R).
   - `age_gap_mortality_models.R`: Cox proportional-hazards models relating
     each modality's AI-estimated age gap to all-cause mortality,
     individually and in combination; adjusted survival curves;
     discrimination metrics (Harrell's C-index, time-dependent AUC);
     sex/disease subgroup analyses; phenotype-explainability analyses;
     multimodal fusion sensitivity analysis; proportional-hazards
     diagnostics.
   - `age_gap_mortality_models_functions.R`: helper functions used above
     (plotting, score standardization, HR/metric extraction, bootstrap
     confidence intervals, subgroup-model runners).

## Use of AI tools

Large language model tools were used to assist with code review,
documentation, and preparation of this code for public release. All analyses
were run and verified by the authors.

## Methods summary

- Age gap = AI-estimated age minus chronological age on the exam date, for
  each modality.
- A multimodality composite score is the average of the per-modality age
  gaps (each first standardized to mean 0, SD 1), with the composite itself
  re-standardized to mean 0, SD 1. Hazard ratios for composite scores are
  reported per 1-SD increase in the composite.
- C-index and time-dependent AUC confidence intervals are computed by
  bootstrap resampling.
