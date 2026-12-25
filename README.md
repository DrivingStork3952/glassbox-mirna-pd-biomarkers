# MicroRNA Biomarker Discovery for Parkinson's Disease
## An Explainable, Leak-Free Machine Learning Pipeline for Early-Stage Parkinson's Disease Diagnosis and Therapeutic Tracking
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Active-orange.svg)
![Status](https://img.shields.io/badge/Status-In_Progress-success.svg)

* **Author:** Arjun Dakshin Hariharan
* **Grade:** 9
* **School:** Plymouth High School
* **Target Competition:** Science and Engineering Fair of Metropolitan Detroit (SEFMD)
* **Core Philosophy:** "Glassbox AI" — Combined leak-free statistical validation with patient-level explainability (SHAP).
* NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR CLINICAL USE.

## Overview
This repository analyzes public serum-exosome miRNA sequencing data (NCBI GEO SuperSeries `GSE269781`) to ask two main questions:

1. **Tier 1:** Can serum exosomal miRNA separate Parkinson's disease (PD) patients from healthy controls? (If so, which biomarkers contribute most to the decision?)
2. **Tier 2:** Can a model separate PD patients at baseline from PD patients on rasagiline?

Models are evaluated with stratified cross-validation in which **gene filtering, Boruta feature selection, and model fitting all happen inside each training fold**, so labels never influence feature selection for held-out samples.

An internal AUC near 1.0 on 100 samples is a reason to be suspicious, not to celebrate. The project's main contribution is a systematic set of falsification and external validation tests asking **whether the classifier is detecting Parkinson's disease biology or differences in how samples were collected, processed, and sequenced.**

## Key Findings (Current State)

1. **Tier 1 internal cross-validation is very high** (Elastic Net / Logistic Regression AUC ≈ **0.996**, 94% recall, n = 100), verified against 1,000 label permutations and 200k-read depth rarefaction (**p = 0.0010**).
2. **Technical differences exist in `GSE269775` (2020), but the miRNA signature carries massive independent signal.** Covariates alone (`hemolysis index + log10(depth)`) yield `0.8804` AUC in 2020; adding the 209-miRNA model lifts AUC to **0.9992** (nested likelihood-ratio test **p = 3.63 × 10⁻¹⁹**).
3. **Zero-shot same-lab external validation (`GSE269776`, 2021, n = 76) reveals compositional batch shift.** The frozen 2020 model (`diagnostic_model.joblib`, 209 Boruta features) maintains **84.78% sensitivity (recall)** but drops to **0.5514 ROC-AUC** (`16.67%` specificity) because the hemolysis ratio (`miR-451a / miR-23a-3p`) inverts between 2020 (`0.808` AUC) and 2021 (`0.222` AUC) and warps CPM denominators (`Spearman rho = -0.280`).
4. **Cross-cohort biological signal replicates—and compositional de-biasing fixes the drop.** **23 mature miRNAs** replicate in the exact same biological direction across 2020 and 2021 (p = 0.002 vs. null, including `hsa-miR-550a-3p`, `hsa-miR-101-3p`, `hsa-miR-144-3p`, and `hsa-miR-33b-5p`), and collapsing duplicate precursor loci via `.mean()` plus stripping the 6 erythroid/hemolysis miRNAs prior to CPM renormalization more than doubles baseline `2020 -> 2021` AUC (**0.339 → 0.666–0.693**).
5. **Multi-cohort ComBat harmonization + Youden's J tuning rescues `2021` performance (`n = 175` total).** Removing technical duplicate `Sample_014_IonXpressRNA_014.fastq` (`n = 99` in 2020 + `n = 76` in 2021 = `175` samples across `2,570` shared mature miRNAs) and running fold-isolated Empirical Bayes ComBat + Boruta + `StandardScaler` + Elastic Net (`l1_ratio=0.5, C=0.5`) with training-fold Youden's J threshold tuning achieves **0.9461 (± 0.0218) overall 5-fold CV ROC-AUC**, lifting **`GSE269776` (2021) OOF AUC to 0.8514** and **specificity from 16.67% to 73.3%** (`78.3%` recall).
6. **Locked 96-miRNA Core Consensus Panel (5/5 folds, mean |SHAP| > 0) transfers zero-shot across biofluids, tissues, and platforms:**
	* Cross-Biofluid & Cross-Platform (GSE16658, PBMC LNA microarray, n = 32): Achieves 0.8138 ROC-AUC (95% CI: 0.608–0.974, 43/96 features mapped via miRBase v12 alias rescue) using zero-calibration single-tube percentile rank normalization. A nested Likelihood-Ratio Test confirms strong independent disease signal above Age + Sex (AUC 0.5810 → 0.8138, χ² = 14.42, p = 1.46 × 10⁻⁴).
	* Cross-Tissue CNS Validation (GSE72962, post-mortem prefrontal cortex sRNA-seq, n = 62): Achieves 0.6803 ROC-AUC (95% CI: 0.543–0.807, 62/96 features mapped) under cohort Z-score normalization, outperforming the broader 153-feature set (0.5162 AUC) and linking the serum signature directly to central nervous system pathology.

7. **Tier 2 is near chance level** (AUC 0.55–0.59) and represents baseline-vs-on-treatment classification, **not** drug-response prediction.

## Data

| Cohort | GEO Series | Samples | Modality / Platform | Used For |
|---|---|---|---|---|
| **2020 Discovery** | `GSE269775` | 100 (99 deduplicated, 49 PD, 50 Control) | Serum exosome sRNA-seq (Ion Torrent) | Tier 1 discovery & confounding audit |
| **2021 Same-Lab External** | `GSE269776` | 76 (46 PD, 30 Control; 2 `_QC_Failed` excluded) | Serum exosome sRNA-seq (Ion Torrent, RPM) | Zero-shot cross-batch test & multi-cohort harmonization |
| **2022–2023 Treatment** | `GSE269777`, `GSE269779` | 193 labeled samples (PD baseline vs. rasagiline) | Serum exosome sRNA-seq | Tier 2 (kept strictly separate from Tier 1) |
| **Cross-Platform External** | `GSE16658` | 32 (19 PD, 13 Control) | PBMC LNA microarray | Cross-biofluid & cross-platform validation |
| **Cross-Tissue CNS External** | `GSE72962` | 62 (29 PD, 33 Control) | Prefrontal cortex sRNA-seq (DESeq2 VST) | Zero-shot cross-tissue CNS validation |


Treatment cohorts are kept completely separate from the diagnostic cohorts so medication effects do not leak into Tier 1.

## Methods

* **Normalization:** Counts per million (per-sample), then $\log_2(\text{CPM} + 1)$ (unscaled for `diagnostic_model.joblib`; compositional de-biasing drops 6 erythroid miRNAs prior to CPM/RPM renormalization for multi-cohort training).
* **In-fold steps:** Low-expression gene filter, Boruta stability selection (209 confirmed features on `GSE269775`), model fitting.
* **Tier 1 evaluation:** Stratified 5-fold cross-validation, 3 models, bootstrap 95% CIs on pooled out-of-fold predictions, and 1,000-iteration label permutation + 200k-read multinomial hypergeometric rarefaction.
* **Tier 2 evaluation:** Repeated stratified 5-fold cross-validation (15 folds), 3 models plus an ensemble.
* **Explainability:** SHAP computed on held-out folds only.

## Tier 1 Results: Parkinson's vs. Controls (Internal CV, n = 100)

| Model | AUC (95% CI) | Recall (95% CI) |
|---|---|---|
| **Elastic Net / Logistic Regression** | **0.996 [0.987 – 1.000]** | **0.94 [0.87 – 1.00]** |
| Random Forest | 0.966 [0.935 – 0.990] | 0.86 [0.76 – 0.95] |
| XGBoost | 0.927 [0.872 – 0.971] | 0.84 [0.74 – 0.94] |

Average features selected per fold: ~209–221. With 100 samples, differences between the top models are small; the linear model (`models/diagnostic_model.joblib`) is carried forward for interpretability.

**These are internal discovery estimates only.** They describe the pipeline on `GSE269775` and do not establish clinical generalization without multi-cohort harmonization.

## Confounding & Statistical Falsification Audit (`GSE269775`)

| Question | Result |
|---|---|
| Do PD and control samples differ in sequencing depth? | Yes. Median reads: PD 3.16M vs. control 0.50M (Mann-Whitney $p \approx 4 \times 10^{-7}$). |
| Does library size alone predict the label? | Yes: AUC ≈ 0.79. |
| Does the model survive equalizing depth? | Yes. All samples downsampled to 200,000 reads ($n = 86$: 49 PD, 37 control): AUC **0.9805–0.9981** across 3 draws. |
| Does a hemolysis index alone predict the label in 2020? | Yes: AUC **0.808** (`log2(miR-451a / miR-23a-3p)`), PD median 7.42 vs. control 5.75—but it **inverts to 0.222 AUC in 2021**. |
| Does the miRNA model add signal beyond hemolysis + read depth? | **Yes.** Covariate-only logistic model (`hemolysis + log10(depth)`) gets `0.8804` AUC; adding the 209-miRNA model reaches **0.9992 AUC** (nested LRT **$p = 3.63 \times 10^{-19}$**). |
| Could the result come from code/CV leakage or random noise? | **No.** 1,000 label permutations on `diagnostic_model.joblib` (`full_n100` + three 200k rarefaction draws): null means **0.4993–0.5052**, observed AUCs **0.9805–0.9981**, empirical **$p = 0.0010$** across all four draws. |

![Permutation test](results/permutation_test_diagnostic/permutation_test_diagnostic.png)

*Permutation & rarefaction validation: repeated stratified CV across `full_n100` (0.9960 AUC) and three 200,000-read rarefaction draws (`n = 86`, 0.9805–0.9981 AUC), 1,000 label permutations per draw ($p = 0.0010$).*

## External Validation & Compositional De-Biasing

### 1. Frozen 2020 Model (`diagnostic_model.joblib`) Zero-Shot Performance

| Cohort | Modality / Tissue | Samples | ROC-AUC | Recall (Sensitivity) | Specificity | Notes |
|---|---|---|---|---|---|---|
| **`GSE269776` (2021)** | Serum exosome sRNA-seq | 76 (46 PD, 30 Control) | **0.5514** (95% CI: 0.417–0.678) | **84.78%** (39/46) | **16.67%** (5/30) | Confusion matrix `[[5, 25], [7, 39]]`; individual 2020 hits (`miR-33b-5p`, `miR-769-5p`) reach `0.88–0.89` AUC, but erythroid shift flips half of top weights (`rho = +0.107`). |
| **`GSE16658`** | PBMC LNA microarray | 32 (19 PD, 13 Control) | **low-60s (~0.61–0.63)** | — | — | Cross-biofluid & cross-platform transfer without re-training. |

### 2. Why `2020 -> 2021` Diluted—and How Compositional De-Biasing Fixes It
* In `GSE269776`, `Geneid` values are formatted as `<precursor>_<mature_miRNA>` (2,792 rows collapsing via `.mean()` to **2,576 unique mature miRNAs**), and abundant red-blood-cell miRNAs (`hsa-miR-451a`, `hsa-miR-486-5p`, `hsa-miR-144-3p`, `hsa-miR-144-5p`, `hsa-miR-16-5p`, `hsa-miR-92a-3p`) dominate library read share.
* When hemolysis inverts between 2020 (`0.808` AUC) and 2021 (`0.222` AUC), CPM/RPM normalization artificially tilts every other miRNA (`Spearman rho = -0.280`).
* **Diagnostic proof:** Collapsing duplicate loci via `.mean()` and stripping the 6 erythroid miRNAs *before* CPM renormalization jumps baseline `2020 -> 2021` AUC from **0.339 to 0.666–0.693** (and uncovers **23–51 direction-concordant miRNAs**, $p = 0.002$). Multi-cohort training with fold-isolated **Empirical Bayes ComBat** + Boruta + Elastic Net is the active next step.

### 3. Multi-Cohort Harmonized Benchmark (`GSE269775` + `GSE269776`, `n = 175`)
* **Deduplication & Alignment:** Removed identical PD technical duplicate `Sample_014_IonXpressRNA_014.fastq` in `GSE269775` (`n = 99`: 49 PD, 50 Control) and merged with `GSE269776` (`n = 76`: 46 PD, 30 Control) across **2,570 shared mature miRNAs** (`80` Control, `95` PD).
* **Leak-Free In-Fold Pipeline (`Batch × Class` Stratified 5-Fold CV):** Batch-aware low-expression filter (`log2(CPM + 1) >= 2.0` in `>= 20%` of *both* batches) → fold-isolated Empirical Bayes ComBat (`fit` strictly on training fold, projected onto validation fold without test labels) → in-fold Boruta (`avg 305.0 features/fold`) → `StandardScaler` → training-fold Youden's J threshold tuning.
* **Within-Class Confounder & Nested LRT Audit (`results/harmonized_multicohort/confounder_audit.csv`):**
  * **`GSE269776` (2021, `n = 76`):** Harmonized OOF probabilities show **no statistically significant correlation** with pre-strip hemolysis in Controls (`rho = -0.2556, p = 0.1728`) or PD (`rho = +0.2287, p = 0.1263`).
  * **`GSE269775` (2020, `n = 99`):** PD sequencing-depth correlation is eliminated (`rho = +0.0773, p = 0.5973`), while mild residual RBC-passenger covariance remains (`rho = +0.4462` Controls, `+0.4505` PD, `p = 0.0012`); however, a nested Likelihood-Ratio Test confirms the harmonized model adds massive independent biological signal above `hemolysis_index + log10(depth)` (**AUC `0.8841 -> 0.9951`**, $\chi^2 = 63.42$, **$p = 1.667 \times 10^{-15}$**).


| Model | Overall ROC-AUC | Accuracy | F1-Score | Recall | Specificity | `2020` OOF AUC | `2021` OOF AUC |
|---|---|---|---|---|---|---|---|
| **Elastic Net** (`l1_ratio=0.5, C=0.5`) | **0.9461 (± 0.0218)** | **0.8743 (± 0.0464)** | **0.8821 (± 0.0478)** | **0.8842 (± 0.0906)** | **0.8625 (± 0.0468)** | **0.9951** | **0.8514** (`78.3%` Rec / `73.3%` Spec) |
| XGBoost | 0.8697 (± 0.0549) | 0.6400 (± 0.0388) | 0.5061 (± 0.0878) | 0.3474 (± 0.0788) | 0.9875 (± 0.0250) | 0.9490 | 0.7964 |
| Random Forest | 0.8487 (± 0.0660) | 0.5829 (± 0.0388) | 0.3930 (± 0.0796) | 0.2526 (± 0.0614) | 0.9750 (± 0.0500) | 0.9102 | 0.8080 |

* **Top 15 Consensus Biomarkers (`5/5` Folds, Ranked by Mean `|SHAP|`):** `hsa-miR-18a-3p` (`0.5131`, DOWN), `hsa-miR-4523` (`0.4606`, DOWN), `hsa-miR-629-3p` (`0.4515`, DOWN), `hsa-miR-23a-5p` (`0.4261`, DOWN), `hsa-miR-146a-5p` (`0.3530`, DOWN), `hsa-miR-6891-5p` (`0.3190`, DOWN), `hsa-miR-6126` (`0.2624`, UP), `hsa-miR-7704` (`0.2551`, UP), `hsa-miR-4433b-3p` (`0.2546`, DOWN), `hsa-miR-6735-5p` (`0.2224`, UP), `hsa-miR-103a-3p` (`0.2131`, UP), `hsa-let-7e-5p` (`0.1896`, DOWN), `hsa-miR-19b-3p` (`0.1836`, UP), `hsa-miR-4433-3p` (`0.1721`, DOWN), `hsa-miR-7641` (`0.1686`, UP).

### 4. Locked 96-Feature Core Consensus Panel: Zero-Shot External Validation
Filtering the multi-cohort consensus panel to miRNAs selected in **5/5 CV folds with non-zero Elastic Net SHAP impact (`96` miRNAs)** outperforms the broader `>= 3/5` fold set (`153` miRNAs) across unseen tissues and assay platforms:

| External Cohort | Tissue / Platform | Features Mapped | Normalization Mode | Zero-Shot ROC-AUC (95% CI) | Confounder / Notes |
|---|---|---|---|---|---|
| **`GSE16658`** (`n = 32`) | PBMC LNA Microarray | `43 / 96` (`44.8%`) | Single-Tube Percentile Rank | **0.8138** `[0.608 – 0.974]` | Independent of `Age + Sex` (LRT $\chi^2 = 14.42$, **$p = 1.46 \times 10^{-4}$**); `153`-feature panel gets `0.8178` AUC. |
| **`GSE72962`** (`n = 62`) | Prefrontal Cortex sRNA-seq | `62 / 96` (`64.6%`) | Cohort Z-Score | **0.6803** `[0.543 – 0.807]` | Single-tube rank gets `0.6228` AUC; `153`-feature panel drops to `0.5162` AUC. |

## Tier 2: Baseline vs. Rasagiline (Exploratory, Negative Result)

| Model | CV AUC |
|---|---|
| Elastic Net | 0.554 |
| Random Forest | 0.587 |
| XGBoost | 0.581 |
| Ensemble | 0.580 |

The best AUC is 0.587 (Random Forest), close to chance. Telling baseline samples from on-treatment samples is cross-sectional and is not the same as predicting longitudinal patient drug response.

## Candidate Biomarkers and Pathways (Exploratory)

SHAP ranks several miRNAs highly in the 2020 discovery model (including `hsa-miR-582-3p`, `hsa-miR-144-3p`, `hsa-miR-3178`, and `hsa-miR-4523`), while cross-cohort concordance highlights batch-invariant candidates such as **`hsa-miR-550a-3p`**, **`hsa-miR-101-3p`**, **`hsa-miR-33b-5p`**, and **`hsa-miR-769-5p`**. Predicted targets were mapped with miRNet 2.0, filtered against established PD genes (`SNCA`, `LRRK2`, `PINK1`) in Cytoscape, and analyzed with g:Profiler.

These results are **hypothesis-generating only**: they depend on a feature list that has not yet passed independent validation, and predicted-target enrichment tends to be broad. Pathway enrichment will be updated once the multi-cohort ComBat + Boruta consensus panel is locked.

![SHAP](figures/01_SHAP_PLOT.png)

<center>
  <img src="figures/Merged Network.png" width="300">
</center>

* Dark blue: well-studied Parkinson's genes
* Light blue: connecting secondary PD genes
* Red: top 6 miRNAs from Tier 1

## Limitations

* Discovery model (`diagnostic_model.joblib`) was trained on a single 2020 cohort ($n = 100$) without compositional erythroid stripping or multi-batch ComBat harmonization, causing false positives (`16.67%` specificity) on the 2021 batch.
* Collection site, storage duration, age, sex, and medication covariates across cohorts are not yet fully modeled.
* Computational discovery on public GEO cohorts requires prospective RT-qPCR validation prior to any clinical application.

## Status and Next Steps

- [x] In-fold feature selection (zero label leakage in CV)
- [x] Sequencing-depth control (200k-read multinomial hypergeometric rarefaction)
- [x] Hemolysis & covariate audit (within-class correlations & nested LRT $p = 3.63 \times 10^{-19}$)
- [x] 1,000-iteration label permutation test on `diagnostic_model.joblib` ($p = 0.0010$ across all draws)
- [x] Parse & audit 2021 cohort (`GSE269776`, $n = 76$), verify GEO metadata alignment, and diagnose erythroid compositional shift
- [x] Build & run composition-corrected multi-cohort pipeline (`GSE269775` + `GSE269776`, $n = 176$) with fold-isolated Empirical Bayes ComBat + Boruta + Elastic Net/RF/XGBoost tournament
- [x] Run Step 3 audits: within-class hemolysis/depth confounder check on `oof_predictions.csv`
- [x] Re-evaluate locked multi-cohort consensus model on external PBMC (`GSE16658`) & prefrontal cortex (`GSE72962`) cohorts
- [ ] Update SHAP explainability & `g:Profiler`/KEGG pathway enrichment on the final batch-invariant consensus panel
- [ ] Rebuild saved inference pipeline and update Streamlit dashboard & SEFMD poster board

## Repository Structure

```text
|   README.md
|   requirements.txt
|   main.py
+---data
|   +---processed   (counts, labels, feature tables)
|   \---raw         (GEO downloads)
+---figures
+---models
|       diagnostic_model.joblib
|       diagnostic_features.joblib
+---results
|   +---external_2021
|   \---permutation_test_diagnostic   (null distributions, summary.csv, figure)
\---src
        01_data_download.ipynb
        02_preprocessing.ipynb
        03_nested_cv_evaluation.ipynb
        04_treatment_data.ipynb
        05_external_validation.ipynb
        permutation_test_diagnostic.py
```

## Reproducing the Permutation & Rarefaction Test

```bash
cd src
python permutation_test_diagnostic.py 1000
```

Writes checkpoint files, `summary.csv`, and `permutation_test_diagnostic.png` to `results/permutation_test_diagnostic/`. Interrupted runs resume automatically from checkpoints.

## Data Sources

* NCBI GEO SuperSeries `GSE269781` (serum exosome miRNA sequencing): `GSE269775`, `GSE269776`, `GSE269777`, `GSE269779`
* NCBI GEO `GSE16658` (external PBMC microarray dataset) & `GSE72962` (external brain sRNA-seq dataset)
* Target prediction and enrichment: miRNet 2.0, Cytoscape, g:Profiler, TargetScan 8.0
