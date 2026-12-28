# MicroRNA Biomarker Discovery for Parkinson's Disease
## An Explainable, Leak-Free Machine Learning Pipeline for Early-Stage Parkinson's Disease Diagnosis and Therapeutic Tracking
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Active-orange.svg)
![Status](https://img.shields.io/badge/Status-Validation_Complete-success.svg)

* **Author:** Arjun Dakshin Hariharan
* **Grade:** 9
* **School:** Plymouth High School
* **Dashboard:** https://glassbox-mirna-pd-biomarkers-ghtonhsupjutjubcaiuasd.streamlit.app/
* **Target Competition:** Science and Engineering Fair of Metropolitan Detroit (SEFMD) / Regeneron ISEF
* **Core Philosophy:** "Glassbox AI" — Combined leak-free statistical validation with patient-level explainability (SHAP) and experimentally validated pathway biology.
* NOT A MEDICAL DEVICE. NOT FOR DIAGNOSIS OR CLINICAL USE.

## Overview
This repository analyzes public serum-exosome miRNA sequencing data (NCBI GEO SuperSeries `GSE269781`) alongside independent blood and brain cohorts to answer three main questions:

1. **Tier 1 (Diagnostic Discovery & Cross-Platform Generalization):** Can a leak-free, composition-debiased serum exosomal miRNA signature separate Parkinson's disease (PD) patients from healthy controls across independent labs, biofluids, and assay platforms?
2. **Tier 2 (Longitudinal Pharmacodynamic Response):** Does 1 year of rasagiline treatment (`GSE269777` + `GSE269779`, 94 matched pre/post patient pairs) measurably remodel the serum exosome miRNA profile—and does it reverse the Tier 1 diagnostic disease signature?
3. **Tier 3 (*In Silico* Biological & Network Validation):** Do the experimentally validated targets (`miRTarBase v9.0` / `TarBase v9.0` / `miRecords`) of the locked consensus panel converge on established Parkinson's disease genes and neuroprotective signaling pathways (`KEGG` / `Reactome`)?

Models are evaluated with stratified cross-validation in which **gene filtering, Empirical Bayes ComBat harmonization, Boruta feature selection, and model fitting all happen strictly inside each training fold**, so held-out labels never influence feature selection or batch parameter estimation.

An internal AUC near 1.0 on 100 samples is a reason to be suspicious, not to celebrate. The project's main contribution is a systematic set of falsification, external validation, longitudinal treatment, and pathway-convergence tests proving **that the classifier detects genuine Parkinson's disease neurobiology rather than technical sequencing artifacts.**

## Key Findings

1. **Tier 1 internal cross-validation is very high** (Elastic Net / Logistic Regression AUC ≈ **0.996**, 94% recall, n = 100), verified against 1,000 label permutations and 200k-read depth rarefaction (**p = 0.0010**).
2. **Technical differences exist in `GSE269775` (2020), but the miRNA signature carries massive independent signal.** Covariates alone (`hemolysis index + log10(depth)`) yield `0.8804` AUC in 2020; adding the 209-miRNA model lifts AUC to **0.9992** (nested likelihood-ratio test **p = 3.63 × 10⁻¹⁹**).
3. **Zero-shot same-lab external validation (`GSE269776`, 2021, n = 76) reveals compositional batch shift.** The frozen 2020 model (`diagnostic_model.joblib`, 209 Boruta features) maintains **84.78% sensitivity (recall)** but drops to **0.5514 ROC-AUC** (`16.67%` specificity) because the hemolysis ratio (`miR-451a / miR-23a-3p`) inverts between 2020 (`0.808` AUC) and 2021 (`0.222` AUC) and warps CPM denominators (`Spearman rho = -0.280`).
4. **Cross-cohort biological signal replicates—and compositional de-biasing fixes the drop.** **23 mature miRNAs** replicate in the exact same biological direction across 2020 and 2021 (p = 0.002 vs. null, including `hsa-miR-550a-3p`, `hsa-miR-101-3p`, `hsa-miR-144-3p`, and `hsa-miR-33b-5p`), and collapsing duplicate precursor loci via `.mean()` plus stripping the 6 erythroid/hemolysis miRNAs prior to CPM renormalization more than doubles baseline `2020 -> 2021` AUC (**0.339 → 0.666–0.693**).
5. **Multi-cohort ComBat harmonization + Youden's J tuning rescues `2021` performance (`n = 175` total).** Removing technical duplicate `Sample_014_IonXpressRNA_014.fastq` (`n = 99` in 2020 + `n = 76` in 2021 = `175` samples across `2,570` shared mature miRNAs) and running fold-isolated Empirical Bayes ComBat + Boruta + `StandardScaler` + Elastic Net (`l1_ratio=0.5, C=0.5`) with training-fold Youden's J threshold tuning achieves **0.9461 (± 0.0218) overall 5-fold CV ROC-AUC**, lifting **`GSE269776` (2021) OOF AUC to 0.8514** and **specificity from 16.67% to 73.3%** (`78.3%` recall).
6. **Locked 96-miRNA Core Consensus Panel (5/5 folds, mean |SHAP| > 0) transfers zero-shot across biofluids, tissues, and platforms:**
	* **Cross-Biofluid & Cross-Platform (`GSE16658`, PBMC LNA microarray, n = 32):** Achieves **0.8138 ROC-AUC** (95% CI: 0.608–0.974, `43/96` features mapped via miRBase v12 alias rescue) using zero-calibration single-tube percentile rank normalization. A nested Likelihood-Ratio Test confirms strong independent disease signal above Age + Sex (AUC `0.5810 → 0.8138`, $\chi^2 = 14.42$, **$p = 1.46 \times 10^{-4}$**).
	* **Cross-Tissue CNS Validation (`GSE72962`, post-mortem prefrontal cortex sRNA-seq, n = 62):** Achieves **0.6803 ROC-AUC** (95% CI: 0.543–0.807, `62/96` features mapped) under cohort Z-score normalization, outperforming the broader 153-feature set (`0.5162` AUC) and linking the serum signature directly to central nervous system pathology.
7. **Tier 2 Longitudinal Rasagiline Analysis (`GSE269777` + `GSE269779`, n = 193, 94 matched pre/post pairs) reveals a 10-miRNA Pharmacodynamic Reversal Signature:**
	* Resolving GEO sample metadata across all **193 labeled samples** (`96` Baseline PD, `97` 1-Year Rasagiline PD) and matching **94 complete within-patient pre/post pairs** (`188` samples) uncovers **359 nominal** ($p < 0.05$) and **141 FDR-significant** ($q < 0.10$) rasagiline-modulated miRNAs via paired Wilcoxon signed-rank testing (led by `hsa-miR-378f`, $q = 7.31 \times 10^{-5}$, and `hsa-miR-15b-5p`, $q = 7.31 \times 10^{-5}$), with subject-grouped (`StratifiedGroupKFold`) + ComBat-harmonized Elastic Net achieving **0.8637 OOF ROC-AUC**.
	* **10 of 18 miRNAs** overlapping between the **96-miRNA Core Diagnostic Panel** and the **141 rasagiline-responsive miRNAs**—including the top three SHAP-ranked diagnostic biomarkers (`hsa-miR-4523`, `hsa-miR-23a-5p`, and `hsa-miR-4433b-3p`)—bidirectionally reverse their Parkinson's disease direction back toward healthy baseline levels after 1 year of therapy.
8. ***In Silico* Biological & Cytoscape Network Validation confirms convergence on canonical PD pathways:**
	* Experimentally validated target mapping (`miRTarBase v9.0` / `TarBase v9.0` / `miRecords`) links the **96 Core miRNAs** to **7,279 target genes** (**225 convergent hub targets** regulated by $\ge 8$ Core miRNAs) and **158 significant KEGG/Reactome pathways** (`Enrichr`, $\text{FDR} < 0.05$), led by **FoxO signaling** ($\text{FDR} = 2.86 \times 10^{-8}$), **Transcriptional Regulation by TP53** ($\text{FDR} = 1.89 \times 10^{-8}$), **Cellular Senescence** ($\text{FDR} = 7.69 \times 10^{-8}$), **Oxidative Stress Induced Senescence** ($\text{FDR} = 4.27 \times 10^{-7}$), and **p53 signaling** ($\text{FDR} = 4.78 \times 10^{-7}$).
	* In `miRNet 2.0` / `Cytoscape`, **84/96 Core miRNAs** directly target **37/37 curated Parkinson's disease genes** (`SNCA`, `LRRK2`, `PRKN`, `PINK1`, `PARK7`, `GBA1`, `ATP13A2`, `VPS35`, `MAPT`, `AKT1`, `BCL2`, `FOXO3`, `TP53`, `MDM2`, `CDKN1A`, `NFE2L2`, `SIRT1`, `BECN1`, `BDNF`) across **425 experimentally validated edges**.

## Data

| Cohort | GEO Series | Samples | Modality / Platform | Used For |
|---|---|---|---|---|
| **2020 Discovery** | `GSE269775` | 100 (99 deduplicated, 49 PD, 50 Control) | Serum exosome sRNA-seq (Ion Torrent) | Tier 1 discovery & confounding audit |
| **2021 Same-Lab External** | `GSE269776` | 76 (46 PD, 30 Control; 2 `_QC_Failed` excluded) | Serum exosome sRNA-seq (Ion Torrent, RPM) | Zero-shot cross-batch test & multi-cohort harmonization |
| **2022–2023 Treatment** | `GSE269777`, `GSE269779` | 193 labeled samples (**94 matched pre/post pairs**, 97 subjects) | Serum exosome sRNA-seq (Ion Torrent) | Tier 2 longitudinal rasagiline & pharmacodynamic reversal |
| **Cross-Platform External** | `GSE16658` | 32 (19 PD, 13 Control) | PBMC LNA microarray | Cross-biofluid & cross-platform validation |
| **Cross-Tissue CNS External** | `GSE72962` | 62 (29 PD, 33 Control) | Prefrontal cortex sRNA-seq (DESeq2 VST) | Zero-shot cross-tissue CNS validation |

Treatment cohorts are kept completely separate from the diagnostic cohorts so medication effects never leak into Tier 1.

## Methods

* **Normalization:** Counts per million (per-sample), then $\log_2(\text{CPM} + 1)$ (unscaled for `diagnostic_model.joblib`; compositional de-biasing drops 6 erythroid miRNAs prior to CPM/RPM renormalization for multi-cohort training).
* **In-fold steps:** Low-expression gene filter, Empirical Bayes ComBat batch correction, Boruta stability selection (`209` confirmed features on `GSE269775`; `avg 305.0` features/fold on harmonized `n = 175`), `StandardScaler`, model fitting, and training-fold Youden's J threshold tuning.
* **Tier 1 evaluation:** Stratified 5-fold cross-validation (`Batch × Class` stratified for multi-cohort), 3 models, bootstrap 95% CIs on pooled out-of-fold predictions, and 1,000-iteration label permutation + 200k-read multinomial hypergeometric rarefaction.
* **Tier 2 evaluation:** Direct GEO sample metadata alignment (`n = 193`), paired within-patient Wilcoxon signed-rank testing (`Post − Pre` across `94` matched pairs) with Benjamini-Hochberg FDR correction, and subject-grouped (`StratifiedGroupKFold` by `subject_id`) 5-fold CV.
* **Biological & Network Validation:** Experimentally validated human target retrieval (`miRTarBase v9.0` / `TarBase v9.0` / `miRecords` via `miRNet 2.0` & `Enrichr`), hypergeometric pathway enrichment (`KEGG_2021_Human` and `Reactome_2022`, Benjamini-Hochberg $\text{FDR} < 0.05$), and bipartite regulatory network topology analysis in `Cytoscape`.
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
* **Diagnostic proof:** Collapsing duplicate loci via `.mean()` and stripping the 6 erythroid miRNAs *before* CPM renormalization jumps baseline `2020 -> 2021` AUC from **0.339 to 0.666–0.693** (and uncovers **23–51 direction-concordant miRNAs**, $p = 0.002$). Multi-cohort training with fold-isolated **Empirical Bayes ComBat** + Boruta + Elastic Net resolves the remaining inter-batch variance.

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
Filtering the multi-cohort consensus panel to miRNAs selected in **5/5 CV folds with non-zero Elastic Net SHAP impact (`96` miRNAs)** (`models/harmonized_96_pipeline.joblib`) outperforms the broader `>= 3/5` fold set (`153` miRNAs) across unseen tissues and assay platforms:

| External Cohort | Tissue / Platform | Features Mapped | Normalization Mode | Zero-Shot ROC-AUC (95% CI) | Confounder / Notes |
|---|---|---|---|---|---|
| **`GSE16658`** (`n = 32`) | PBMC LNA Microarray | `43 / 96` (`44.8%`) | Single-Tube Percentile Rank | **0.8138** `[0.608 – 0.974]` | Independent of `Age + Sex` (LRT $\chi^2 = 14.42$, **$p = 1.46 \times 10^{-4}$**); `153`-feature panel gets `0.8178` AUC. |
| **`GSE72962`** (`n = 62`) | Prefrontal Cortex sRNA-seq | `62 / 96` (`64.6%`) | Cohort Z-Score | **0.6803** `[0.543 – 0.807]` | Single-tube rank gets `0.6228` AUC; `153`-feature panel drops to `0.5162` AUC. |

## Tier 2: Longitudinal Rasagiline Response (`GSE269777` + `GSE269779`)

### 1. Paired Within-Patient Analysis (`n = 94` Matched Pre/Post Pairs) & Subject-Grouped CV (`n = 193`)
Resolving full NCBI GEO sample metadata across `GSE269777` (`47` Baseline PD, `47` 1-Yr Rasagiline PD) and `GSE269779` (`49` Baseline PD, `50` 1-Yr Rasagiline PD) yielded **193 labeled serum exosome samples** across **97 unique subjects**, including **94 complete matched pre/post patient pairs** (`188` samples):

* **Paired Wilcoxon Signed-Rank Test (`Post − Pre`, `n = 94` Pairs):** Identified **359 nominal** ($p < 0.05$) and **141 FDR-significant** ($q < 0.10$, Benjamini-Hochberg) rasagiline-modulated miRNAs (`results/tier2_treatment/paired_wilcoxon_rasagiline.csv`):

| Rank | miRNA | Paired Median Shift ($\Delta \log_2	ext{CPM}$) | Paired Mean Shift ($\Delta \log_2	ext{CPM}$) | % Patients Increased | Wilcoxon $p$-value | FDR $q$-value |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`hsa-miR-378f`** | +0.9656 | +1.2719 | 76.6% | $4.14 	imes 10^{-8}$ | **$7.31 	imes 10^{-5}$** |
| **2** | **`hsa-miR-15b-5p`** | -1.3274 | -1.1601 | 21.3% | $6.46 	imes 10^{-8}$ | **$7.31 	imes 10^{-5}$** |
| **3** | **`hsa-miR-4785`** | +1.7278 | +1.7916 | 75.5% | $1.18 	imes 10^{-7}$ | **$8.90 	imes 10^{-5}$** |
| **4** | **`hsa-miR-501-5p`** | +1.0185 | +1.2063 | 72.3% | $3.74 	imes 10^{-7}$ | **$2.12 	imes 10^{-4}$** |
| **5** | **`hsa-miR-675-5p`** | +1.3285 | +1.3492 | 68.1% | $6.96 	imes 10^{-7}$ | **$2.76 	imes 10^{-4}$** |
| **6** | **`hsa-miR-423-3p`** | +0.4750 | +0.6708 | 74.5% | $7.30 	imes 10^{-7}$ | **$2.76 	imes 10^{-4}$** |
| **7** | **`hsa-miR-129-2-3p`** | +1.6070 | +1.2912 | 74.5% | $9.39 	imes 10^{-7}$ | **$3.04 	imes 10^{-4}$** |
| **8** | **`hsa-miR-19b-1-5p`** | +0.7468 | +1.1114 | 73.4% | $1.23 	imes 10^{-6}$ | **$3.47 	imes 10^{-4}$** |
| **9** | **`hsa-miR-193a-5p`** | +0.7983 | +0.9778 | 72.3% | $1.48 	imes 10^{-6}$ | **$3.73 	imes 10^{-4}$** |
| **10** | **`hsa-miR-622`** | +1.4708 | +1.3977 | 75.5% | $2.92 	imes 10^{-6}$ | **$6.22 	imes 10^{-4}$** |

* **Subject-Grouped + ComBat-Harmonized Classification (`StratifiedGroupKFold` by `subject_id`, `n = 193`):**
  * **Elastic Net:** **0.8637 OOF ROC-AUC**
  * **XGBoost:** **0.8563 OOF ROC-AUC**
  * **Random Forest:** **0.8308 OOF ROC-AUC**

![Tier 2 Paired Rasagiline Deltas](figures/07_TIER2_PAIRED_DELTAS.png)

### 2. Pharmacodynamic Reversal Signature (`Tier 1 Core-96` $\times$ `Tier 2 Rasagiline-141`)
Intersecting the locked **96-miRNA Core Diagnostic Panel** with the **141 FDR-significant rasagiline-responsive miRNAs** uncovered **18 shared biomarkers**, of which **10 bidirectionally reverse their Parkinson's disease expression shift** back toward healthy baseline after 1 year of rasagiline therapy—including the top three SHAP-ranked diagnostic features (`hsa-miR-4523`, `hsa-miR-23a-5p`, and `hsa-miR-4433b-3p`):

| SHAP Rank | miRNA | Tier 1 PD Direction | Mean `\|SHAP\|` | Tier 2 1-Yr Rasagiline Shift ($\Delta \log_2 \text{CPM}$) | Rasagiline FDR ($q$) | Validated PD / Neuroprotection Targets (`miRNet` / `miRTarBase`) |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **`hsa-miR-4523`** | DOWN in PD | **0.4606** | **+1.2464 (UP)** | $7.52 \times 10^{-4}$ | `ATP13A2` (`PARK9`), `CASTOR2`, `DYRK2` |
| **2** | **`hsa-miR-23a-5p`** | DOWN in PD | **0.4261** | **+0.7820 (UP)** | $6.70 \times 10^{-3}$ | `PTEN`, `FOXO3`, `SIRT1`, `BDNF`, `BECN1`, `TNF` |
| **3** | **`hsa-miR-4433b-3p`** | DOWN in PD | **0.2546** | **+0.6047 (UP)** | $3.54 \times 10^{-2}$ | `MDM2`, `ZNF460`, `ABCF2` |
| **4** | **`hsa-miR-4433-3p`** | DOWN in PD | **0.1721** | **+0.8956 (UP)** | $2.90 \times 10^{-3}$ | Convergent `miR-4433` family member |
| **5** | **`hsa-miR-134-5p`** | DOWN in PD | **0.1427** | **+0.8214 (UP)** | $5.23 \times 10^{-2}$ | `LRRK2`, `TP53`, `VEGFA`, `XIAP` |
| **6** | **`hsa-miR-16-2-3p`** | UP in PD | **0.0666** | **-0.8006 (DOWN)** | $1.47 \times 10^{-2}$ | `CDKN1A`, `MDM2`, `MTOR`, `TNF`, `XIAP` |
| **7** | **`hsa-miR-935`** | UP in PD | **0.0423** | **-0.5560 (DOWN)** | $9.62 \times 10^{-2}$ | `BECN1`, `FOXO1`, `MDM2`, `XIAP` |
| **8** | **`hsa-miR-5096`** | DOWN in PD | **0.0316** | **+0.7686 (UP)** | $4.96 \times 10^{-2}$ | `TNRC6B`, `ZNF460`, `ALDOA`, `CRK` |
| **9** | **`hsa-miR-326`** | DOWN in PD | **0.0212** | **+0.6695 (UP)** | $1.47 \times 10^{-2}$ | `AKT1`, `VEGFA`, `CCND1`, `AGO1` |
| **10** | **`hsa-miR-423-3p`** | DOWN in PD | **0.0062** | **+0.4750 (UP)** | $2.76 \times 10^{-4}$ | `CDKN1A`, `BCL2`, `SIRT1`, `BECN1`, `PINK1`, `PARK7`, `SOD1`, `MTOR` |

## *In Silico* Biological, Pathway & Network Validation (`Core-96` Consensus Panel)

To verify mechanistic plausibility on the locked **96-miRNA Core Consensus Panel**, experimentally validated human miRNA–target interactions (`miRTarBase v9.0`, `TarBase v9.0`, `miRecords`) were mapped via `miRNet 2.0` and `Enrichr`:

### 1. Target Convergence & Enriched Pathways (`KEGG_2021_Human` & `Reactome_2022`)
* **Core-96 Target Convergence:** Mapped all **96 Core miRNAs** to **7,279 experimentally validated target genes**, narrowing to **225 high-confidence convergent hub genes** targeted by $\ge 8$ Core-96 miRNAs (led by `CDKN1A` targeted by **19** miRNAs, `CELF1` and `NUFIP2` by **15**, and `CCND2`, `NACC2`, `PLAGL2`, `TNRC6B`, `UBN2`, `XIAP`, `YY1`, `ZNF460` by **14**).
* **Core-96 Pathway Enrichment (`158` significant pathways at $\text{FDR} < 0.05$):**
  * **FoxO signaling pathway** (`KEGG_2021_Human`, $\text{FDR} = 2.86 \times 10^{-8}$)
  * **Transcriptional Regulation by TP53** (`Reactome_2022`, $\text{FDR} = 1.89 \times 10^{-8}$) & **p53 signaling pathway** (`KEGG_2021_Human`, $\text{FDR} = 4.78 \times 10^{-7}$)
  * **Cellular Senescence** (`Reactome_2022`, $\text{FDR} = 7.69 \times 10^{-8}$) & **Oxidative Stress Induced Senescence** (`Reactome_2022`, $\text{FDR} = 4.27 \times 10^{-7}$)
  * **Cellular Responses to Stress** (`Reactome_2022`, $\text{FDR} = 2.28 \times 10^{-7}$)
* **10-miRNA Reversal Subset Enrichment (`1,064` validated targets; `61` multi-hit genes $\ge 2$ reversal miRNAs; `20` KEGG pathways at $\text{FDR} < 0.05$):**
  * **MAPK signaling pathway** (`KEGG_2021_Human`, $\text{FDR} = 1.01 \times 10^{-2}$; `RPS6KA5`, `ERBB2`, `KRAS`, `CRK`, `HSPA1B`, `VEGFA`)
  * **ErbB signaling pathway** (`KEGG_2021_Human`, $\text{FDR} = 2.39 \times 10^{-2}$; `ERBB2`, `KRAS`, `CRK`)

![Biological Validation & Reversal](figures/08_BIOLOGICAL_VALIDATION.png)

### 2. `miRNet 2.0` / `Cytoscape` Parkinson's Disease Regulatory Network
* **100% Curated PD Gene Coverage:** Filtering the `miRNet 2.0` human interactome (`17,114` genes, `164,689` validated edges) against **37 established Parkinson's disease & neuroprotection genes** confirmed that **84/96 Core miRNAs** directly regulate **37/37 PD genes** across **425 experimentally validated edges** (`MDM2` targeted by **25** miRNAs, `CDKN1A` and `IGF1R` by **23**, `MAPK1` by **22**, `PTEN` by **18**, `AKT1`, `VEGFA`, and `NFE2L2` by **17**, `VPS35`, `SOD2`, and `XIAP` by **16**, `SIRT1` by **15**, `BCL2` by **13**, `LRRK2` by **8**, `PINK1` and `PARK7` by **7**, `PRKN` by **4**, `GBA1` by **3**, `SNCA` by **2**, and `ATP13A2` by `hsa-miR-4523`).

<center>
  <img src="figures/G.png" width="550">
</center>

* Orange diamonds: 37 curated Parkinson's disease & neuroprotection genes (`SNCA`, `LRRK2`, `PRKN`, `PINK1`, `PARK7`, `GBA1`, `ATP13A2`, `AKT1`, `BCL2`, `FOXO3`, etc.)
* Blue circles: Key Core-96 & rasagiline-reversal hub miRNAs

## Limitations

* The initial single-cohort discovery model (`diagnostic_model.joblib`) was trained on `GSE269775` ($n = 100$) without compositional erythroid stripping or multi-batch ComBat harmonization, causing false positives (`16.67%` specificity) on the 2021 batch—an issue resolved by the locked multi-cohort `96`-miRNA pipeline (`models/harmonized_96_pipeline.joblib`).
* Collection site, storage duration, and medication covariates across external cohorts are not uniformly annotated in public GEO records.
* Computational discovery and *in silico* target validation on public GEO cohorts require prospective wet-lab RT-qPCR validation prior to any clinical application.

## Status and Next Steps

- [x] In-fold feature selection (zero label leakage in CV)
- [x] Sequencing-depth control (200k-read multinomial hypergeometric rarefaction)
- [x] Hemolysis & covariate audit (within-class correlations & nested LRT $p = 3.63 \times 10^{-19}$)
- [x] 1,000-iteration label permutation test on `diagnostic_model.joblib` ($p = 0.0010$ across all draws)
- [x] Parse & audit 2021 cohort (`GSE269776`, $n = 76$), verify GEO metadata alignment, and diagnose erythroid compositional shift
- [x] Build & run composition-corrected multi-cohort pipeline (`GSE269775` + `GSE269776`, $n = 175$) with fold-isolated Empirical Bayes ComBat + Boruta + Elastic Net/RF/XGBoost tournament
- [x] Run within-class hemolysis/depth confounder check on `oof_predictions.csv` & lock `96`-miRNA Core Consensus Panel (`models/harmonized_96_pipeline.joblib`)
- [x] Re-evaluate locked multi-cohort consensus model on external PBMC (`GSE16658`) & prefrontal cortex (`GSE72962`) cohorts + Age/Sex LRT audit
- [x] Complete Tier 2 longitudinal rasagiline analysis (`GSE269777` + `GSE269779`, `n = 193`, `94` matched pre/post pairs) & uncover the 10-miRNA pharmacodynamic reversal signature
- [x] Complete *in silico* biological validation (`miRTarBase v9.0` / `TarBase v9.0` / `Enrichr` KEGG & Reactome + `miRNet 2.0` / `Cytoscape` PD regulatory network)
- [x] Update Streamlit dashboard & finalize SEFMD / ISEF poster board and oral defense

## Reproducing the Permutation & Rarefaction Test

```bash
cd src
python permutation_test_diagnostic.py 1000
```

Writes checkpoint files, `summary.csv`, and `permutation_test_diagnostic.png` to `results/permutation_test_diagnostic/`. Interrupted runs resume automatically from checkpoints.

## Data Sources

* NCBI GEO SuperSeries `GSE269781` (serum exosome miRNA sequencing): `GSE269775`, `GSE269776`, `GSE269777`, `GSE269779`
* NCBI GEO `GSE16658` (external PBMC microarray dataset) & `GSE72962` (external brain sRNA-seq dataset)
* Target prediction, enrichment & network biology: miRTarBase v9.0, TarBase v9.0, miRecords, miRNet 2.0, Enrichr (`KEGG_2021_Human`, `Reactome_2022`), Cytoscape, TargetScan 8.0
