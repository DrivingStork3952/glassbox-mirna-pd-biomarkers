# MicroRNA Biomarker Discovery for Parkinson's Disease
## An Explainable, Leak-Free Machine Learning Pipeline for Early-Stage Parkinson's Disease Diagnosis and Therapeutic Tracking
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
[![License: MIT](https://shields.io)](https://opensource.org)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Active-orange.svg)
![Status](https://img.shields.io/badge/Status-In_Progress-success.svg)

* **Author:** Arjun Dakshin Hariharan
* **Grade:** 9
* **School:** Plymouth Highschool
* **Target Competition:** Science and Engineering Fair of Metropolitan Detroit(SEFMD)
* **Core Philosophy:** "Glassbox AI" - Combined leak-free statistical validation with patient-level explainability (SHAP).

## Overview
This repo contains a leak-free computational biology and machine learning pipeline designed for discovering novel miRNA biomarkers associated with PD(Parkinson's Disease). This pipeline employs expression filtering methods, including Boruta feature selection, Monte Carlo Cross-Validation over stratified train-test splits, and log2(Cpm+1) transformation, and compares the loop against three different model types (Elastic Net, Random Forest, and XGBoost). 

Instead of trusting a singular AUC score, model metrics are determined with AUC, F1, Accuracy, Precision, and across 95% bootstraped confidence intervals. Biomarker importance is measured via SHAP values.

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
**Tier 1: Diagnostic Model:** Used Elastic Net achieved near perfect discrimination betweed PD and Controls. Top biomarker `mir-4523`

**Tier 2: Drug Response Model:** Used Random Forest model and achieved metrics in the high 60's because of the data only consisting of PD(Baseline) and PD(Rasagiline Treatment). Top biomarker `mir-7641`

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
## Repository Structure
```
|   .gitignore
|   README.md
|   requirements.txt
|   
+---data
|   +---processed
|   |       final_aligned_labels.csv
|   |       raw_counts.csv
|   |       selected_biomarkers.csv
|   |       X_features.csv
|   |       y_labels.csv
|   |       
|           
+---figures
|       01_SHAP_PLOT.png
|       02_ROC_CV_Band.png
|       03_BOOTSTRAPPED_METRICS.png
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
```    

## Data Sourcing
All the cohorts used in this project are from the NCBI GEO's GSE269781 SuperSeries. After attempting to use dataset GSE269776, it is shown that it is completely corrupted, rendering the data useless. I worked around this by building my model on the balanced dataset GSE269775 and achieved remarkable scores(without leakage). The drug response model uses datasets GSE269777 and GSE269779 to identify PD Baseline and PD Rasagaline Treatment samples.

## Future Plans
* Build a Streamlit Dashboard that allows users to input samples and get a detailed shap insight into the diagnosis and the probablitity of Parkinson's Disease.
* Create a comprehensive competitive trifold poster board with documentation, links, qr codes, results, methodolody, etc.
* Turn this project into a clinical tool usable by people all around the world.
* Use TargetScan with KeggPathway Validation(or similar) to biologically validate top mirnas to get a thorough answer for the reason the model chose those features.
* Contanct professors for mentorship and refinement of the project
