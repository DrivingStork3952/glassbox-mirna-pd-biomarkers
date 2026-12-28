import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# --- Page Config & Research Disclaimer ---
st.set_page_config(
    page_title="Glassbox miRNA PD Biomarker Engine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

ERYTHROID_MIRNAS = [
    "hsa-miR-451a",
    "hsa-miR-486-5p",
    "hsa-miR-144-3p",
    "hsa-miR-144-5p",
    "hsa-miR-16-5p",
    "hsa-miR-92a-3p",
]


# --- Cached Loaders ---
@st.cache_resource
def load_models():
    t1_path = os.path.join("models", "harmonized_96_pipeline.joblib")
    t2_path = os.path.join("models", "therapeutic_rasagiline_pipeline.joblib")
    t1_bundle = joblib.load(t1_path) if os.path.exists(t1_path) else None
    t2_bundle = joblib.load(t2_path) if os.path.exists(t2_path) else None
    return t1_bundle, t2_bundle


@st.cache_data
def load_results():
    data = {}
    paths = {
        "consensus": os.path.join(
            "results", "harmonized_multicohort", "consensus_biomarkers_shap.csv"
        ),
        "wilcox": os.path.join(
            "results", "tier2_treatment", "paired_wilcoxon_rasagiline.csv"
        ),
        "overlap": os.path.join(
            "results", "biological_validation", "tier1_tier2_18_overlap.csv"
        ),
        "enrich_96": os.path.join(
            "results", "biological_validation", "core96_kegg_reactome_enrichment.csv"
        ),
        "enrich_rev": os.path.join(
            "results", "biological_validation", "reversal10_kegg_reactome_enrichment.csv"
        ),
        "hubs": os.path.join(
            "results", "biological_validation", "core96_hub_targets_8plus.csv"
        ),
    }
    for key, p in paths.items():
        if os.path.exists(p):
            data[key] = pd.read_csv(p, index_col=0 if key == "consensus" else None)
        else:
            data[key] = None
    return data


def preprocess_sample(raw_series: pd.Series) -> pd.Series:
    """Collapse <precursor>_<mature> -> mature miRNA, strip 6 erythroid miRNAs, normalize to log2(CPM + 1)."""
    s = raw_series.copy()
    s.index = [
        str(idx).split("_")[-1].strip() if "_" in str(idx) else str(idx).strip()
        for idx in s.index
    ]
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    s = s.groupby(s.index).mean()
    s = s.drop(index=[m for m in ERYTHROID_MIRNAS if m in s.index], errors="ignore")
    total = s.sum()
    if total > 0:
        cpm = (s / total) * 1e6
        return np.log2(cpm + 1.0)
    return s


def compute_linear_shap_contributions(
    x_scaled_row: np.ndarray, clf, feature_names: list
) -> pd.DataFrame:
    """Exact linear SHAP contributions: coef_i * x_scaled_i (since StandardScaler centers training mean to 0)."""
    coefs = clf.coef_[0]
    contribs = coefs * x_scaled_row
    df = pd.DataFrame({
        "miRNA": feature_names,
        "SHAP_Contribution": contribs,
        "Abs_SHAP": np.abs(contribs),
        "Direction": np.where(
            contribs >= 0, "Increases PD Risk (+)", "Decreases PD Risk (-)"
        ),
    }).sort_values("Abs_SHAP", ascending=False)
    return df


def build_synthetic_demo_sample(
    core_96: list, consensus_df: pd.DataFrame, profile: str
) -> pd.Series:
    """Generate realistic demo count vectors matching each biological state."""
    seed = (
        42
        if profile == "Untreated PD Patient"
        else (7 if profile == "Healthy Control" else 99)
    )
    rng = np.random.default_rng(seed)
    counts = pd.Series(
        rng.integers(50, 400, size=2500),
        index=[f"hsa-miR-bg-{i}" for i in range(2500)],
        dtype=float,
    )
    for m in core_96:
        is_up_in_pd = False
        if consensus_df is not None and m in consensus_df.index:
            is_up_in_pd = (
                str(consensus_df.loc[m, "pd_direction"]).strip().startswith("UP")
            )
        if profile == "Healthy Control":
            counts[m] = (
                rng.integers(80, 220) if is_up_in_pd else rng.integers(600, 1800)
            )
        elif profile == "Untreated PD Patient":
            counts[m] = (
                rng.integers(900, 2600) if is_up_in_pd else rng.integers(20, 120)
            )
        else:  # 1-Yr Rasagiline-Treated PD
            counts[m] = (
                rng.integers(250, 650) if is_up_in_pd else rng.integers(450, 1300)
            )
    # Add realistic erythroid reads to test live compositional stripping
    counts["hsa-miR-451a"] = 85000.0
    counts["hsa-miR-486-5p"] = 42000.0
    return counts


# --- Load Resources ---
t1_bundle, t2_bundle = load_models()
res = load_results()

# --- Sidebar ---
with st.sidebar:
    st.title("🧬 Glassbox miRNA Engine")
    st.caption(
        "Explainable, Leak-Free Biomarker Pipeline for Early-Stage Parkinson's Disease"
    )
    st.warning(
        "⚠️ **Research Prototype Only:** Not a medical device. Not for clinical "
        "diagnosis or treatment decisions."
    )
    st.divider()

    st.markdown("### Pipeline Status")
    st.success(
        "✅ Tier 1 Core-96 Model Loaded"
        if t1_bundle
        else "❌ Missing `harmonized_96_pipeline.joblib`"
    )
    st.success(
        "✅ Tier 2 Rasagiline Model Loaded"
        if t2_bundle
        else "ℹ️ Tier 2 Bundle Optional"
    )

    st.divider()
    st.markdown("### Key Validation Benchmarks")
    st.markdown(
        "- **Multi-Cohort CV (`n=175`):** `0.9461` ROC-AUC\n"
        "- **2021 External Batch (`n=76`):** `0.8514` OOF AUC\n"
        "- **PBMC Blood (`GSE16658`, `n=32`):** `0.8138` AUC\n"
        "- **Prefrontal Cortex (`GSE72962`, `n=62`):** `0.6803` AUC\n"
        "- **Paired Rasagiline (`94` pairs):** `141` FDR < 0.10 miRNAs"
    )
    st.divider()
    st.caption(
        "Author: Arjun Dakshin Hariharan • Plymouth High School • SEFMD / ISEF"
    )

# --- Header ---
st.title("Explainable microRNA Biomarker Discovery for Parkinson's Disease")
st.markdown(
    "A **leak-free, compositionally de-biased machine learning framework** pairing "
    "single-tube diagnostic risk scoring (**96 Core Consensus miRNAs**) with "
    "longitudinal rasagiline response tracking and experimentally validated pathway biology."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Single-Patient Inference & SHAP",
    "📊 Multi-Cohort & Confounder Audit",
    "💊 Tier 2: Longitudinal Rasagiline",
    "🕸️ Pathway & Network Biology",
])

# ==============================================================================
# TAB 1: SINGLE-PATIENT INFERENCE & GLASSBOX SHAP EXPLAINABILITY
# ==============================================================================
with tab1:
    st.subheader("Single-Sample Diagnostic & Treatment Signature Analyzer")
    if t1_bundle is None:
        st.error(
            "`models/harmonized_96_pipeline.joblib` not found. Run your multi-cohort "
            "training pipeline first."
        )
    else:
        col_in1, col_in2 = st.columns([1.2, 1.0])
        with col_in1:
            input_mode = st.radio(
                "Select Input Source:",
                [
                    "Demo Patient Profile (Simulated Counts)",
                    "Upload Patient miRNA CSV / TSV",
                ],
                horizontal=True,
            )

        sample_raw = None
        if input_mode == "Demo Patient Profile (Simulated Counts)":
            with col_in2:
                demo_choice = st.selectbox(
                    "Choose Synthetic Patient Profile:",
                    [
                        "Untreated PD Patient",
                        "Healthy Control",
                        "1-Yr Rasagiline-Treated PD",
                    ],
                )
            sample_raw = build_synthetic_demo_sample(
                t1_bundle["core_features"], res["consensus"], demo_choice
            )
        else:
            uploaded = st.file_uploader(
                "Upload a 2-column CSV/TSV (`miRNA`, `Count` or `CPM`) or "
                "single-sample expression matrix:",
                type=["csv", "tsv", "txt"],
            )
            if uploaded is not None:
                sep = "\t" if uploaded.name.endswith((".tsv", ".txt")) else ","
                df_up = pd.read_csv(uploaded, sep=sep)
                if df_up.shape[1] >= 2:
                    sample_raw = pd.Series(
                        df_up.iloc[:, 1].values,
                        index=df_up.iloc[:, 0].astype(str).values,
                    )

        if sample_raw is not None:
            log2_vec = preprocess_sample(sample_raw)
            core_96 = t1_bundle["core_features"]

            # Zero-calibration Single-Tube Percentile Rank Alignment
            rk_vec = log2_vec.rank(pct=True)
            x_t1 = pd.DataFrame(0.5, index=["Patient"], columns=core_96)
            matched_t1 = [m for m in core_96 if m in rk_vec.index]
            x_t1.loc["Patient", matched_t1] = rk_vec[matched_t1].values

            x_t1_scaled = t1_bundle["scaler_rank"].transform(x_t1)
            pd_prob = float(t1_bundle["model_rank"].predict_proba(x_t1_scaled)[0, 1])

            # Optional Tier 2 Rasagiline Signature Score
            ras_prob = None
            if t2_bundle is not None:
                t2_feats = t2_bundle["features"]
                x_t2 = pd.DataFrame(0.0, index=["Patient"], columns=t2_feats)
                matched_t2 = [m for m in t2_feats if m in log2_vec.index]
                x_t2.loc["Patient", matched_t2] = log2_vec[matched_t2].values
                ras_prob = float(
                    t2_bundle["model"].predict_proba(
                        t2_bundle["scaler"].transform(x_t2)
                    )[0, 1]
                )

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Tier 1 PD Risk Probability",
                f"{pd_prob:.1%}",
                delta="Elevated" if pd_prob >= 0.5 else "Low Risk",
                delta_color="inverse",
            )
            m2.metric(
                "Core-96 Panel Coverage",
                f"{len(matched_t1)} / 96",
                f"{len(matched_t1) / 96:.0%} mapped",
            )
            m3.metric(
                "Erythroid Strip Status",
                "6 RBC miRNAs Removed",
                "Compositional Guard Active",
            )
            if ras_prob is not None:
                m4.metric(
                    "Tier 2 Rasagiline Signature",
                    f"{ras_prob:.1%}",
                    "On-Therapy Profile" if ras_prob >= 0.5 else "Baseline-Like",
                )
            else:
                m4.metric(
                    "Inference Mode",
                    "Single-Tube Rank",
                    "Zero Cohort Calibration",
                )

            # Glassbox Patient-Level SHAP Waterfall / Bar Breakdown
            shap_df = compute_linear_shap_contributions(
                x_t1_scaled[0], t1_bundle["model_rank"], core_96
            )
            top_k = shap_df.head(15).iloc[::-1]

            col_plot, col_tbl = st.columns([1.3, 1.0])
            with col_plot:
                st.markdown(
                    "#### Patient-Level Glassbox SHAP Explanation (Top 15 Drivers)"
                )
                fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=200)
                colors = [
                    "#d62728" if v >= 0 else "#1f77b4"
                    for v in top_k["SHAP_Contribution"]
                ]
                ax.barh(
                    top_k["miRNA"],
                    top_k["SHAP_Contribution"],
                    color=colors,
                    edgecolor="black",
                    alpha=0.88,
                )
                ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
                ax.set_xlabel(
                    "Log-Odds SHAP Contribution (Red = Pushes Toward PD | "
                    "Blue = Pushes Toward Control)",
                    fontsize=8.5,
                    fontweight="bold",
                )
                ax.set_title(
                    "Individual Sample Feature Attribution (Exact Linear SHAP)",
                    fontsize=10,
                    fontweight="bold",
                )
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with col_tbl:
                st.markdown("#### Top Contributing Biomarkers")
                display_shap = shap_df[
                    ["miRNA", "SHAP_Contribution", "Direction"]
                ].head(15).copy()
                display_shap["SHAP_Contribution"] = display_shap[
                    "SHAP_Contribution"
                ].round(4)
                st.dataframe(
                    display_shap,
                    use_container_width=True,
                    hide_index=True,
                    height=410,
                )

# ==============================================================================
# TAB 2: MULTI-COHORT HARMONIZATION & CONFOUNDER AUDIT
# ==============================================================================
with tab2:
    st.subheader("Tier 1 Discovery, Compositional De-Biasing & External Validation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "2020 Discovery (GSE269775)",
        "0.996 ROC-AUC",
        "p = 0.0010 (1,000 Permutations)",
    )
    c2.metric(
        "Harmonized CV (n=175)",
        "0.9461 ROC-AUC",
        "2021 OOF lifted 0.551 -> 0.851",
    )
    c3.metric(
        "PBMC Blood (GSE16658)",
        "0.8138 ROC-AUC",
        "Age+Sex LRT p = 1.46e-4",
    )
    c4.metric(
        "Brain Cortex (GSE72962)",
        "0.6803 ROC-AUC",
        "Zero-Shot CNS Transfer",
    )
    st.markdown(
        """
        Why Compositional De-Biasing Was Essential:
        - **Hemolysis & Depth Audit:** In GSE269775 (2020), the hemolysis ratio
          (`log2(miR-451a / miR-23a-3p)`) predicts PD status at 0.808 AUC, but inverts
          to 0.222 AUC in GSE269776 (2021), distorting raw CPM denominators
          (Spearman rho = -0.280).
        - **Nested Likelihood-Ratio Proof:** Adding the miRNA panel above
          `hemolysis_index + log10(depth)` lifts AUC from 0.8841 -> 0.9951
          (χ² = 63.42, p = 1.67 × 10⁻¹⁵), while within-class hemolysis correlation
          in GSE269776 drops to non-significance (p > 0.12).
        """
    )
    fig_col1, fig_col2 = st.columns(2)
    with fig_col1:
        perm_fig = os.path.join(
            "results", "permutation_test_diagnostic", "permutation_test_diagnostic.png"
        )
        if os.path.exists(perm_fig):
            st.image(
                perm_fig,
                caption="1,000-Iteration Label Permutation & 200k-Read Rarefaction Audit",
                use_container_width=True,
            )
    with fig_col2:
        shap_fig = os.path.join("figures", "01_SHAP_PLOT.png")
        if os.path.exists(shap_fig):
            st.image(
                shap_fig,
                caption="Global SHAP Biomarker Importance",
                use_container_width=True,
            )
    if res["consensus"] is not None:
        st.markdown(
            "#### Locked 96-miRNA Core Consensus Panel (5/5 CV Folds, Mean |SHAP| > 0)"
        )
        st.dataframe(res["consensus"].reset_index(), use_container_width=True, height=320)

# ==============================================================================
# TAB 3: TIER 2 LONGITUDINAL RASAGILINE RESPONSE
# ==============================================================================
with tab3:
    st.subheader(
        "Tier 2: Paired Longitudinal 1-Year Rasagiline Analysis (GSE269777 + GSE269779)"
    )
    t1, t2, t3 = st.columns(3)
    t1.metric("Matched Patient Pairs", "94 Patients", "188 Paired Pre/Post Samples (193 Total)")
    t2.metric("Rasagiline-Modulated miRNAs", "141 (FDR q < 0.10)", "359 Nominal (p < 0.05)")
    t3.metric("Subject-Grouped CV AUC", "0.8637 ROC-AUC", "Elastic Net (0.8563 XGB / 0.8308 RF)")
    st.info(
        "Cross-Tier Convergence Finding: Out of 18 miRNAs shared between the locked "
        "96-miRNA diagnostic panel and the 141 FDR-significant rasagiline-responsive "
        "miRNAs, 10 shift opposite to their PD disease direction (consistent with a 50% "
        "null across all 18), including the top 3 highest-SHAP diagnostic biomarkers "
        "(hsa-miR-4523, hsa-miR-23a-5p, and hsa-miR-4433b-3p), all of which shift "
        "significantly toward healthy baseline after 1 year of therapy (q < 0.04)."
    )
    col_t2_a, col_t2_b = st.columns(2)
    with col_t2_a:
        f7 = os.path.join("figures", "07_TIER2_PAIRED_DELTAS.png")
        if os.path.exists(f7):
            st.image(
                f7,
                caption="Top 15 Paired Within-Patient Rasagiline Shifts (Post − Pre)",
                use_container_width=True,
            )
    with col_t2_b:
        if res["overlap"] is not None:
            st.markdown("#### 18 Shared Tier 1 × Tier 2 Biomarkers")
            st.dataframe(res["overlap"], use_container_width=True, height=430)
    if res["wilcox"] is not None:
        with st.expander("View Full Paired Wilcoxon Signed-Rank Table (All Tested miRNAs)"):
            st.dataframe(res["wilcox"], use_container_width=True)

# ==============================================================================
# TAB 4: IN SILICO BIOLOGICAL & NETWORK VALIDATION
# ==============================================================================
with tab4:
    st.subheader(
        "Experimentally Validated Targets, Enrichr Pathways & Cytoscape Network"
    )
    b1, b2, b3 = st.columns(3)
    b1.metric("Validated Human Targets", "7,279 Genes", "225 Convergent Hubs (≥8 Core miRNAs)")
    b2.metric("Enriched Pathways (FDR < 0.05)", "158 Pathways", "KEGG 2021 Human & Reactome 2022")
    b3.metric("Curated PD Gene Coverage", "37 / 37 Genes", "425 Validated Edges (84/96 miRNAs)")
    f8 = os.path.join("figures", "08_BIOLOGICAL_VALIDATION.png")
    if os.path.exists(f8):
        st.image(
            f8,
            caption="Cross-Tier Therapeutic Shifts & Enriched Neuroprotection/Stress Pathways",
            use_container_width=True,
        )
    f9 = os.path.join("figures", "09_MIRNET_PD_NETWORK.png")
    if os.path.exists(f9):
        st.markdown("#### miRNet / Cytoscape Parkinson's Disease Regulatory Network")
        st.image(
            f9,
            caption="Bipartite Regulatory Network: 37 Curated PD Genes & Key Core/Reversal miRNAs",
            use_container_width=True,
        )
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if res["enrich_96"] is not None:
            st.markdown("#### Top Core-96 Hub Pathways (FoxO, p53, Senescence)")
            st.dataframe(res["enrich_96"].head(20), use_container_width=True, height=340)
    with col_p2:
        if res["enrich_rev"] is not None:
            st.markdown("#### Reversal-Subset Pathways (MAPK & ErbB Signaling)")
            st.dataframe(res["enrich_rev"].head(20), use_container_width=True, height=340)