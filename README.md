# MicroRNA Biomarker Discovery for Parkinson's Disease
## An Explainable, Leak-Free Machine Learning Pipeline for Early-Stage Parkinson's Disease Diagnosis and Therapeutic Tracking
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Active-orange.svg)
![Status](https://img.shields.io/badge/Status-In_Progress-success.svg)

* **Author:** Arjun Dakshin Hariharan
* **Grade:** 9
* **School:** Plymouth Highschool
* **Target Competition:** Science and Engineering Fair of Metropolitan Detroit(SEFMD)
* **Core Philosophy:** "Glassbox AI" - Combined leak-free statistical validation with patient-level explainability (SHAP).
* NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR CLINICAL USE.

## Overview
This repository analyses public serum-exosome mirna sequencing data(NCBIGEO SuperSeries GSE269781) to ask two main questions:

1. **Tier 1**: Can serum exosomal miRNA seperate Parkinson's disease (PD) patients from helathy controls?(If so what biomarkers contribute the most to the decision)
2. **Tier 2**: Can a model seperate PD Patients at baseline from PD patients on rasagiline?

Models are evaluated with stratified cross-valdation in which **gene fileting, Boruta feature selection, and model fitting all happen inside each training fold**, so labels never influence feature selection for held-out samples.

It is to be acknowledged that an internal AUC near 1.0 on 100 samples is a reson to be suspicios, not to celebrate. So the project's main contribution is a set of tests asking **whether the classifier is detecting Parkinson's disease or differences in how the samples were collected and sequenced.**

## Key findings (so far)
 
1. **Tier 1 internal cross-validation is very high** (Elastic Net AUC ≈ 0.996, n = 100), but this has **not** been validated on independent data.
2. **The two groups differ technically.** PD samples have about 6x more sequencing reads than controls, and PD samples show more of a red-blood-cell (hemolysis) signature. Either could inflate a classifier.
3. **The signal is not explained by sequencing depth or by the hemolysis index I tested.** After equalizing depth, the model still scores 0.96–0.98. In samples matched on hemolysis, it still scores 0.89–0.97. Other handling differences (collection site, storage time) have not been ruled out.
4. **A first external test on a different dataset (GSE16658) gave AUC 0.486, which is chance.** That test was not a fair comparison (different platform, 54 of 209 features missing), so it neither confirms nor refutes the model. A properly designed external test is in progress.
5. **Tier 2 is at chance level** (AUC 0.55–0.59) and is a baseline-vs-on-treatment classification, **not** a prediction of drug response.
 
## Data
 
| Cohort | GEO series | Samples | Used for |
|---|---|---|---|
| 2020 | GSE269775 | 50 PD, 50 control | Tier 1 |
| 2022, 2023 | GSE269777, GSE269779 | 193 labeled samples (PD baseline vs PD on rasagiline) | Tier 2 |
| 2021 | GSE269776 | not used | Could not be parsed with the same loader; re-inspection in progress |
| External | GSE16658 | 32 (19 PD, 13 control), microarray | External test (redesign in progress) |
 
Treatment cohorts are kept separate from the diagnostic cohort so that medication effects do not leak into Tier 1.
 
## Methods
 
* **Normalization:** counts per million (per-sample), then log2(CPM + 1)
* **In-fold steps:** low-expression gene filter, (Tier 2: MAD prefilter), Boruta feature selection, scaling, model fitting
* **Tier 1 evaluation:** stratified 5-fold cross-validation, 3 models, bootstrap 95% CIs on pooled out-of-fold predictions
* **Tier 2 evaluation:** repeated stratified 5-fold cross-validation (15 folds), 3 models plus an ensemble
* **Explainability:** SHAP computed on held-out folds only
 
## Tier 1 results: Parkinson's vs controls (internal CV, n = 100)
 
| Model | AUC (95% CI) | Recall (95% CI) |
|---|---|---|
| Elastic Net | 0.996 [0.987 – 1.000] | 0.94 [0.87 – 1.00] |
| Random Forest | 0.966 [0.935 – 0.990] | 0.86 [0.76 – 0.95] |
| XGBoost | 0.927 [0.872 – 0.971] | 0.84 [0.74 – 0.94] |
 
Average features selected per fold: about 221. With 100 samples, differences between the three models are within noise.
 
**These are internal estimates only.** They describe the whole pipeline (selection plus fitting) on this cohort, not a final model, and they do not show that the model works on new patients.
 
## Confounding audit
 
All checks below use the same leakage-controlled approach (in-fold gene filter, in-fold MAD top-200 features, scaled logistic regression) unless noted.
 
| Question | Result |
|---|---|
| Do PD and control samples differ in sequencing depth? | Yes. Median reads: PD 3.16M vs control 0.50M (Mann-Whitney p ≈ 4e-7). |
| Does library size alone predict the label? | Yes: AUC ≈ 0.79. |
| Does the model survive equalizing depth? | Yes. All samples reduced to 200,000 reads (n = 86: 49 PD, 37 control): AUC 0.96–0.98, versus 0.977 before. |
| Do samples differ in composition at equal depth? | Yes. miR-451a (an abundant red-blood-cell miRNA) makes up about 48% of reads, higher in PD (54%) than controls (41%). |
| Does a hemolysis index alone predict the label? | Yes: AUC ≈ 0.82. The index is log2(miR-451a / miR-23a-3p), a standard hemolysis marker. PD median 7.38 vs control 5.77 (p ≈ 4e-7). |
| Is the model just using the top erythroid miRNAs? | No. Dropping 9 erythroid-associated miRNAs: AUC 0.966 vs 0.959. |
| What if hemolysis is regressed out of every feature (inside each fold)? | AUC falls to ≈ 0.84. This is probably an overcorrection, since it also removes any real signal correlated with hemolysis. |
| What if PD and control samples are matched on hemolysis? | In matched samples (n ≈ 54–58), the hemolysis index alone gives AUC ≈ 0.62–0.69, while the miRNA model still gives AUC ≈ 0.89–0.97. A small residual imbalance remains. |
| Could the result come from noise or leakage in the pipeline? | No. 2,000 label permutations per rarefaction draw: permuted AUC centered near 0.5 (maximum about 0.8), observed AUC 0.965–0.981, p ≤ 0.0005. |
 
![Permutation test](figures/06_PERMUTATION_TEST_REAL.png)
 
*Permutation test: leakage-controlled pipeline, 2,000 label permutations per rarefaction draw, n = 86. The three panels reuse the same samples, so they are one test, not three.*
 
**What this shows:** the classifier's signal is not explained by sequencing depth or by the hemolysis index, and it is not an artifact of the cross-validation procedure.
 
**What this does not show:** that the signal is Parkinson's biology. Collection site, storage time, and other handling differences are unmeasured, and the permutation test cannot address confounds because shuffled labels break those links too.
 
## External validation (in progress)
 
A first test on GSE16658 (n = 32, 19 PD and 13 control) gave **AUC = 0.486, which is chance.** It should not be read as evidence for or against the model:
 
* GSE16658 is a microarray, while the model was trained on sequencing counts.
* 54 of the 209 model features could not be matched and were zero-filled.
* Newer miRNAs (miR-5xxx/6xxx family) probably have no probe on an older array.
* Different measurement scale, and the specimen type needs to be confirmed.
 
A fair redesign (miRNAs measurable on both platforms, within-dataset standardization, AUC reported without a tuned threshold) is next.
 
## Tier 2: baseline vs rasagiline (exploratory, negative result)
 
| Model | CV AUC |
|---|---|
| Elastic Net | 0.554 |
| Random Forest | 0.587 |
| XGBoost | 0.581 |
| Ensemble | 0.580 |
 
The best AUC is 0.587 (Random Forest). This is close to chance. The task is telling baseline samples from on-treatment samples, which is not the same as predicting whether a patient responds to the drug. Sample labels are being re-verified against GEO metadata, and a paired within-patient analysis may be more appropriate than classification.
 
## Candidate biomarkers and pathways (exploratory)
 
SHAP ranks several miRNAs highly, including miR-4523, which I did not find in the PD literature I checked. Predicted targets of the top 6 miRNAs were found with miRNet 2.0, filtered against established PD genes (SNCA, LRRK2, PINK1) in Cytoscape, and analyzed with g:Profiler.
 
These results are **hypothesis-generating only**: they depend on a feature list that has not yet passed independent validation, and predicted-target enrichment tends to be broad. A model using only the top 6 features has not been evaluated yet.
 
![SHAP](figures/01_SHAP_PLOT.png)
 
<center>
  <img src="figures/Merged Network.png" width="300">
</center>
 
* Dark blue: well-studied Parkinson's genes
* Light blue: connecting secondary PD genes
* Red: top 6 miRNAs from Tier 1
 
## Limitations
 
* One cohort, one lab, n = 100 (86 after depth control). No successful independent validation yet.
* Hemolysis is measured with one proxy index. Collection site, storage, and other handling details are unknown.
* Age, sex, and medication status have not yet been examined as confounders.
* The final deployed model is trained on all 100 samples, so no performance number applies to it. Cross-validation estimates describe the pipeline, not that model.
* Hyperparameters were set by hand, with no inner tuning loop.
 
## Status and next steps
 
- [x] In-fold feature selection (no label leakage in CV)
- [x] Sequencing-depth control
- [x] Hemolysis audit (index, matching, adjustment)
- [x] Real permutation test (replaces an earlier placeholder plot, now removed)
- [ ] Verify Tier 1 labels against GEO sample metadata
- [ ] Review GEO and paper methods for sample collection and processing
- [ ] Check age, sex, and medication covariates
- [ ] Fair external validation (platform-matched features)
- [ ] Inspect the 2021 cohort (GSE269776) as a possible same-lab hold-out
- [ ] Verify Tier 2 labels; paired analysis or reframing
- [ ] Rebuild the final model as one saved pipeline (with scaler) and update the dashboard
- [ ] Evaluate a top-k feature model (is the "top 6" claim supported?)
- [ ] Poster board
- [ ] Seek mentorship from researchers in the field
 
## Repository structure
 
```
|   README.md
|   requirements.txt
|   main.py
+---data
|   +---processed   (counts, labels, feature tables)
|   \---raw         (GEO downloads)
+---figures
+---models
+---results
|   \---permutation_test   (null distributions, summary.csv, figure)
\---src
        01_data_download.ipynb
        02_preprocessing.ipynb
        03_nested_cv_evaluation.ipynb
        04_treatment_data.ipynb
        05_external_validation.ipynb
        permutation_test.py
```
 
## Reproducing the permutation test
 
```
cd src
python permutation_test.py 2000
```
 
Writes checkpoint files, `summary.csv`, and the figure to `results/permutation_test/`. Interrupted runs resume from the checkpoints.
 
## Data sources
 
* NCBI GEO SuperSeries GSE269781 (serum exosome miRNA sequencing): GSE269775, GSE269776, GSE269777, GSE269779
* NCBI GEO GSE16658 (external microarray dataset)
* Target prediction and enrichment: miRNet 2.0, Cytoscape, g:Profiler, TargetScan 8.0