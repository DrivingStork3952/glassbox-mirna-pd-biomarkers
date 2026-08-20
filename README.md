# MicroRNA Biomarker Discovery for Parkinson's Disease
## An Explainable, Leak-Free Machine Learning Pipeline for Early-Stage Parkinson's Disease Diagnosis and Therapeutic Tracking
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
[![License: MIT](https://shields.io)](https://opensource.org)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Active-orange.svg)
[![Dashboard](https://img.shields.io/badge/Dashboard-Live-brightgreen)](https://arjundakshin.hackclub.app)
![Status](https://img.shields.io/badge/Status-In_Progress-success.svg)

* **Author:** Arjun Dakshin Hariharan
* **Grade:** 9
* **School:** Plymouth Highschool
* **Target Competition:** Science and Engineering Fair of Metropolitan Detroit(SEFMD)
* **Core Philosophy:** "Glassbox AI" - Combined leak-free statistical validation with patient-level explainability (SHAP).
* **Live Web App:** [arjundakshin.hackclub.app](https://arjundakshin.hackclub.app)

## Overview
This repo contains a leak-free computational biology and machine learning pipeline designed for discovering novel miRNA biomarkers associated with PD(Parkinson's Disease). This pipeline employs expression filtering methods, including Boruta feature selection, Monte Carlo Cross-Validation over stratified train-test splits, and log2(Cpm+1) transformation, and compares the loop against three different model types (Elastic Net, Random Forest, and XGBoost). 

Users can interact with the final models, input samples, and view detailed SHAP insights for PD diagnosis directly through the [Streamlit Dashboard](https://arjundakshin.hackclub.app).

Instead of trusting a singular AUC score, model metrics are determined with AUC, F1, Accuracy, Precision, and across 95% bootstraped confidence intervals. Biomarker importance is measured via SHAP values and validated against biological pathways.

## Two-Tiered Empirical Findings and Biomarker Findings
```
                                 [Raw Counts / Metadata]
                                             │
                                   CPM Normalization & Filtering
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
            [TIER 1: DIAGNOSIS]                         [TIER 2: RASAGILINE RESPONSE]
       Parkinson's vs. Healthy Controls           Rasagiline-Treated vs. Untreated / Baseline
                       │                                           │
          Boruta + MCCV Iterations                    Boruta + MCCV Iterations
                       │                                           │
           Elastic Net Lead Model                     Random Forest Lead Model
          (AUC ~0.996, Recall ~0.94)                        (AUC ~0.70, F1 ~0.68)
```
**Tier 1: Diagnostic Model:** Used Elastic Net achieved near perfect discrimination betweed PD and Controls. Top biomarker mir-4523

**Tier 2: Drug Response Model:** Used Random Forest model and achieved metrics in the high 60's because of the data only consisting of PD(Baseline) and PD(Rasagiline Treatment). Top biomarker `mir-589`

**Data Leakage Mitigation:** By running Boruta, Log2(CPM+1), inside the MCCV loop it prevents any sort of data leakage from occuring. Additionally when running a y permutation test on **both** models they achieved AUC's of ~0.4-0.5.

### Current Performance
![Bootstrapped Metrics](figures/03_BOOTSTRAPPED_METRICS.png)
```
                         AUC-ROC           Accuracy                 F1  \
Elastic Net    0.9960 (± 0.0080)  0.9600 (± 0.0374)  0.9589 (± 0.0377)   
Random Forest  0.9660 (± 0.0492)  0.8900 (± 0.0970)  0.8815 (± 0.1101)   
XGBoost        0.9340 (± 0.0662)  0.8500 (± 0.0837)  0.8474 (± 0.0851)   

                         RECALL  
Elastic Net    0.9400 (± 0.0490)  
Random Forest  0.8600 (± 0.1497)  
XGBoost        0.8400 (± 0.1200)  

avg features/fold: 221.4

=== BOOTSTRAPPED 95% CONFIDENCE INTERVALS ===
                       AUC-ROC (95% CI)         Accuracy (95% CI)  \
Elastic Net    0.9964 [0.9871 - 1.0000]  0.9600 [0.9200 - 0.9900]   
Random Forest  0.9664 [0.9346 - 0.9903]  0.8921 [0.8300 - 0.9500]   
XGBoost        0.9267 [0.8723 - 0.9712]  0.8515 [0.7900 - 0.9200]   

                      F1-Score (95% CI)     RECALL SCORE (95% CI)  
Elastic Net    0.9588 [0.9091 - 0.9913]  0.9402 [0.8654 - 1.0000]  
Random Forest  0.8882 [0.8182 - 0.9474]  0.8637 [0.7647 - 0.9546]  
XGBoost        0.8494 [0.7708 - 0.9174]  0.8427 [0.7358 - 0.9388]  
```
### Using SHAP, I identified the following features as potential biomarkers for Parkinson's Disease. 
**Many of the top features are prevelant in PD Literature however the top biomarker mir-4523 is not present in current literature.**
![Shap chart](figures/01_SHAP_PLOT.png)

## Biological Validation & Pathway Enrichment
* **To ensure the model was capturing genuine biological signals rather than statistical noise, the top selected miRNAs were validated against known physiological pathways:** Used miRNet 2.0 to identify the specific genes targeted by the top 6 miRNAs. This gene list was then cross-referenced and filtered through Cytoscape using top established Parkinson's genes (including SNCA, LRRK2, and PINK1).

<center>
  <img src="figures/Merged Network.png" width="300">
</center>


        * Dark blue : highly researched Parkinson's Disase Gene 
        * Light Blue: connecting secondary PD Genes
        * Red: Top 6 mirna biomarkers in tier 1

* The filtered gene targets were analyzed through g:Profiler. Results strongly shows that the top miRNAs correlate to  critical PD-related processes, including the dopamine biosynthetic process, mitochondrion organization, and regulation of autophagy.
<center>
  <img src="figures/gProfiler_hsapiens_2026-08-09_22-26-03.png" width="300">
</center>

## Repository Structure
```
|   .gitignore
|   README.md
|   requirements.txt
|   logo.png
|   main.py
|   
+---data
|   +---processed
|   |       final_aligned_labels.csv
|   |       raw_counts.csv
|   |       selected_biomarkers.csv
|   |       X_features_log2.csv
|   |       X_features.csv
|   |       y_labels.csv
|   |       
|   \---raw
|           GSE16658_family.soft
|           GSE16658_raw_counts.csv
|           GSE269775_raw_counts.xlsx
|           GSE269776_raw_counts.xlsx
|           GSE269777_raw_counts.xlsx
|           GSE269779_raw_counts.xlsx
|           GSE269781_family.soft.gz
|           SraRunTable.csv
|           TargetScan8.0__miR-4523.Human.pr...
|           
+---figures
|       01_SHAP_PLOT.png
|       02_ROC_CV_Band.png
|       03_BOOTSTRAPPED_METRICS.png
|       04_TOP_SHAP_RANKING.png
|       05_CUMULATIVE_SHAP_PANEL.png
|       06_PERMUTATION_TEST.png
|       07_TIER2_DRUG_RESPONSE_ROC.png
|       architecture flowchart.png
|       gProfiler_hsapiens_2026-08-09_22-2...
|       Merged Network.png
|       
+---models
|       diagnostic_features.joblib
|       diagnostic_model.joblib
|       therapeutic_features.joblib
|       therapeutic_model.joblib
|       
\---src
        01_data_download.ipynb
        02_preprocessing.ipynb
        03_nested_cv_evaluation.ipynb
        04_treatment_data.ipynb
        05_external_validation.ipynb
```    

### Data Ingestion and Quality Control
* <u>Data Sourcing</u>: Sourced raw serum exosome microRNA(miRNA) expression profiles from NCBI GEO SuperSeries GSE269781, through maximizing sample size and addressing relevance.
* <u>Quality Control</u>: Conducted manual inspection of selected cohorts’ raw counts files via Visual Studio Code, identifying a critical local dependency error in sub-series GSE269776, causing that specific cohort to be excluded from the diagnostic model.
* <u>Cohort Partitioning</u>: Formed two distinct analytical cohorts: Tier 1 (GSE269775; PD vs Control) for a diagnostic model and Tier 2 (GSE269777 and GSE269779; PD baseline vs PD rasagiline) for therapeutic response prediction.


## Future Plans
* Create a comprehensive competitive trifold poster board with documentation, links, qr codes, results, methodolody, etc.
* Turn this project into a clinical tool usable by people all around the world.
* Contanct professors for mentorship and refinement of the project
