from collections import Counter
import gzip
from pathlib import Path
import re
import urllib.request
import warnings

from boruta import BorutaPy
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)


# ==============================================================================
# 0. STRICT FIT/TRANSFORM EMPIRICAL BAYES COMBAT (ZERO TEST LEAKAGE)
# ==============================================================================
class StrictComBat(BaseEstimator, TransformerMixin):
    """
    Parametric Empirical Bayes ComBat (Johnson et al. 2007) enforcing strict
    fit(X_train, batch_train) -> transform(X_test, batch_test) with NO test
    labels and NO refitting on held-out folds.
    """

    def __init__(self, par_prior=True):
        self.par_prior = par_prior

    def fit(self, X, batch):
        X = np.asarray(X, dtype=np.float64)
        batch = np.asarray(batch)
        self.batches_ = np.unique(batch)
        n_samples, n_features = X.shape

        B_design = np.column_stack(
            [(batch == b).astype(float) for b in self.batches_]
        )
        n_batches = len(self.batches_)
        batch_counts = B_design.sum(axis=0)

        B_hat = np.linalg.lstsq(B_design, X, rcond=None)[0]
        self.grand_mean_ = (batch_counts / n_samples) @ B_hat
        resid = X - B_design @ B_hat
        self.var_pooled_ = np.maximum(
            (resid**2).sum(axis=0) / max(n_samples - n_batches, 1), 1e-8
        )

        Z = (X - self.grand_mean_) / np.sqrt(self.var_pooled_)

        gamma_hat = np.zeros((n_batches, n_features))
        delta_hat = np.zeros((n_batches, n_features))
        for i, b in enumerate(self.batches_):
            idx = batch == b
            gamma_hat[i] = Z[idx].mean(axis=0)
            delta_hat[i] = np.maximum(Z[idx].var(axis=0, ddof=1), 1e-8)

        gamma_bar = gamma_hat.mean(axis=1)
        t2 = np.maximum(gamma_hat.var(axis=1, ddof=1), 1e-8)

        m = delta_hat.mean(axis=1)
        s2 = np.maximum(delta_hat.var(axis=1, ddof=1), 1e-8)
        a_prior = (2 * s2 + m**2) / s2
        b_prior = (m * s2 + m**3) / s2

        self.gamma_star_ = np.zeros_like(gamma_hat)
        self.delta_star_ = np.zeros_like(delta_hat)

        for i, b in enumerate(self.batches_):
            n_b = batch_counts[i]
            Z_b = Z[batch == b]
            g_old = gamma_hat[i].copy()
            d_old = delta_hat[i].copy()
            for _ in range(100):
                g_new = (n_b * t2[i] * gamma_hat[i] + d_old * gamma_bar[i]) / (
                    n_b * t2[i] + d_old
                )
                sum2 = ((Z_b - g_new) ** 2).sum(axis=0)
                d_new = (0.5 * sum2 + b_prior[i]) / (
                    0.5 * n_b + a_prior[i] - 1.0
                )
                d_new = np.maximum(d_new, 1e-8)
                g_diff = np.max(
                    np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-8)
                )
                d_diff = np.max(
                    np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-8)
                )
                g_old, d_old = g_new, d_new
                if g_diff < 1e-4 and d_diff < 1e-4:
                    break
            self.gamma_star_[i] = g_old
            self.delta_star_[i] = d_old

        return self

    def transform(self, X, batch):
        X = np.asarray(X, dtype=np.float64)
        batch = np.asarray(batch)
        Z = (X - self.grand_mean_) / np.sqrt(self.var_pooled_)
        X_adj = np.empty_like(X)

        for i, b in enumerate(self.batches_):
            idx = batch == b
            if np.any(idx):
                Z_adj = (Z[idx] - self.gamma_star_[i]) / np.sqrt(
                    self.delta_star_[i]
                )
                X_adj[idx] = Z_adj * np.sqrt(self.var_pooled_) + self.grand_mean_

        unseen_mask = ~np.isin(batch, self.batches_)
        if np.any(unseen_mask):
            X_adj[unseen_mask] = (
                Z[unseen_mask] * np.sqrt(self.var_pooled_) + self.grand_mean_
            )

        return X_adj


# ==============================================================================
# 1. VERIFY GSE269775 SAMPLE ALIGNMENT AGAINST NCBI GEO METADATA
# ==============================================================================
def verify_gse269775_alignment(
    X20: pd.DataFrame, y20: pd.Series, cache_dir: Path
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    soft_path = cache_dir / "GSE269775_series_matrix.txt.gz"
    url = (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE269nnn/"
        "GSE269775/matrix/GSE269775_series_matrix.txt.gz"
    )

    print("\n=== STEP 1: GSE269775 GEO METADATA ALIGNMENT AUDIT ===")
    assert list(X20.index) == list(
        y20.index
    ), "CRITICAL: X20 index does not match y20 index!"

    if not soft_path.exists():
        try:
            print(f"[GEO Audit] Downloading {url}...")
            urllib.request.urlretrieve(url, soft_path)
        except Exception as exc:
            print(
                f"[GEO Audit] Could not download series matrix ({exc}). Skipping remote check."
            )
            return

    titles, accessions, chars = [], [], []
    with gzip.open(soft_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                accessions = [
                    x.strip('"') for x in line.strip().split("\t")[1:]
                ]
            elif line.startswith("!Sample_characteristics_ch1") and any(
                k in line.lower() for k in ("disease", "group", "diagnosis")
            ):
                chars = [x.strip('"') for x in line.strip().split("\t")[1:]]

    geo_df = pd.DataFrame({"gsm": accessions, "title": titles})
    if chars and len(chars) == len(geo_df):
        geo_df["characteristic"] = chars

    text_col = (
        geo_df["characteristic"]
        if "characteristic" in geo_df
        else geo_df["title"]
    )
    geo_df["geo_label"] = text_col.apply(
        lambda s: 1
        if re.search(r"\b(pd|parkinson)\b", str(s), re.I)
        else (
            0
            if re.search(r"\b(ctrl|control|healthy|hc)\b", str(s), re.I)
            else np.nan
        )
    )

    print(
        f"X20 shape: {X20.shape} | y20 shape: {y20.shape} | GEO samples: {len(geo_df)}"
    )

    if set(X20.index).issubset(set(geo_df["gsm"])):
        aligned_geo = geo_df.set_index("gsm").loc[X20.index, "geo_label"]
        match_rate = (aligned_geo.values == y20.values).mean()
        print(f"Matched by GSM accession IDs. Label agreement: {match_rate:.4f}")
        assert (
            match_rate == 1.0
        ), "CRITICAL: Label mismatch detected against GEO GSM IDs!"
    elif len(geo_df) == len(y20):
        pos_match = (geo_df["geo_label"].values == y20.values).mean()
        print(f"Positional label agreement vs GEO series matrix: {pos_match:.4f}")
        if pos_match < 1.0:
            print(
                "WARNING: Positional labels differ from GEO series matrix order—inspect mapping:"
            )
            print(
                pd.DataFrame({
                    "local_id": X20.index[:10],
                    "local_y": y20.values[:10],
                    "geo_gsm": geo_df["gsm"].values[:10],
                    "geo_title": geo_df["title"].values[:10],
                })
            )
    else:
        print(
            "NOTE: GSE269775 matrix sample count differs from n=100; verify sample IDs if needed."
        )


# ==============================================================================
# 2. LOAD & HARMONIZE COHORTS (GSE269775 + GSE269776)
# ==============================================================================
ERYTHROID_HEMOLYSIS_PANEL = {
    "hsa-miR-451a",
    "hsa-miR-486-5p",
    "hsa-miR-144-3p",
    "hsa-miR-144-5p",
    "hsa-miR-16-5p",
    "hsa-miR-92a-3p",
}


def load_merged_cohorts(root: Path):
    # 2020 Cohort (GSE269775): raw counts -> CPM -> log2(CPM + 1)
    X20_raw = pd.read_csv(root / "data/processed/raw_counts.csv", index_col=0)
    y20_df = pd.read_csv(
        root / "data/processed/final_aligned_labels.csv", index_col=0
    )
    y20 = y20_df.iloc[:, 0].astype(int)

    if X20_raw.shape[0] > X20_raw.shape[1] and (
        X20_raw.index.astype(str).str.startswith("hsa-").any()
    ):
        X20_raw = X20_raw.T
    X20_raw = X20_raw.loc[y20.index]
    X20_raw = X20_raw.loc[:, X20_raw.columns.astype(str).str.startswith("hsa-")]

    verify_gse269775_alignment(X20_raw, y20, root / "data/raw/geo_cache")

    X20_cpm = X20_raw.div(X20_raw.sum(axis=1), axis=0) * 1e6
    X20_log = np.log2(X20_cpm + 1.0)

    # 2021 Cohort (GSE269776): already RPM summing to 1e6
    df21 = pd.read_excel(
        root / "data/raw/GSE269776_2021_CountMatrix.xlsx",
        sheet_name="CountMatrix",
        header=7,
    )
    df21 = df21.loc[:, ~df21.columns.astype(str).str.startswith("Unnamed")]
    gene_col = df21.columns[0]
    df21 = df21[df21[gene_col].astype(str).str.startswith("hsa-")].set_index(
        gene_col
    )

    qc_fail_cols = [c for c in df21.columns if "QC_Failed" in str(c)]
    print(f"\n[GSE269776 QC] Dropping failed samples: {qc_fail_cols}")
    df21 = df21.drop(columns=qc_fail_cols)

    X21_rpm = df21.T.astype(float)
    y21 = pd.Series(
        [1 if re.search(r"pd", str(idx), re.I) else 0 for idx in X21_rpm.index],
        index=X21_rpm.index,
        name="label",
    )
    assert len(X21_rpm) == 76 and y21.sum() == 46 and (y21 == 0).sum() == 30, (
        f"Unexpected GSE269776 counts: n={len(X21_rpm)}, PD={y21.sum()}, "
        f"Ctrl={(y21 == 0).sum()}"
    )

    X21_log = np.log2(X21_rpm + 1.0)
    shared_mirnas = sorted(
        set(X20_log.columns).intersection(set(X21_log.columns))
        - ERYTHROID_HEMOLYSIS_PANEL
    )
    print(
        f"[Feature Space] Shared hsa- miRNAs after dropping "
        f"{len(ERYTHROID_HEMOLYSIS_PANEL)} erythroid markers: {len(shared_mirnas)}"
    )
    X_merged = pd.concat([X20_log[shared_mirnas], X21_log[shared_mirnas]], axis=0)
    y_merged = pd.concat([y20, y21], axis=0)
    batch_merged = pd.Series(
        ["GSE269775_2020"] * len(X20_log) + ["GSE269776_2021"] * len(X21_log),
        index=X_merged.index,
        name="batch",
    )
    return X_merged, y_merged, batch_merged


# ==============================================================================
# 3. FOLD-ISOLATED PIPELINE: BATCH-AWARE FILTER -> COMBAT -> BORUTA -> ELASTIC NET
# ==============================================================================
def run_fold_isolated_cv(
    X: pd.DataFrame, y: pd.Series, batch: pd.Series, mode="stratified_kfold"
):
    if mode == "stratified_kfold":
        strat_key = batch.astype(str) + "_" + y.astype(str)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(X, strat_key))
    elif mode == "leave_one_batch_out":
        splitter = StratifiedGroupKFold(n_splits=2)
        splits = list(splitter.split(X, y, groups=batch))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    oof_probs = np.zeros(len(X))
    fold_aucs = []
    selected_feature_sets = []
    coef_records = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits, 1):
        X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
        y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values
        b_tr, b_te = batch.iloc[tr_idx].values, batch.iloc[te_idx].values

        # Step A: Batch-aware low-expression filter on TRAINING FOLD ONLY
        keep_mask = np.ones(X_tr.shape[1], dtype=bool)
        for b_name in np.unique(b_tr):
            b_sub = X_tr.values[b_tr == b_name]
            min_samp = max(5, int(0.10 * len(b_sub)))
            keep_mask &= (b_sub >= 1.0).sum(axis=0) >= min_samp
        kept_cols = X_tr.columns[keep_mask]
        X_tr_f = X_tr[kept_cols].values
        X_te_f = X_te[kept_cols].values

        # Step B: Fold-isolated ComBat when >=2 batches exist in training fold
        if len(np.unique(b_tr)) > 1:
            combat = StrictComBat(par_prior=True)
            X_tr_c = combat.fit_transform(X_tr_f, b_tr)
            X_te_c = combat.transform(X_te_f, b_te)
        else:
            qt = QuantileTransformer(
                n_quantiles=min(50, len(X_tr_f)),
                output_distribution="normal",
                random_state=42,
            )
            X_tr_c = qt.fit_transform(X_tr_f)
            X_te_c = qt.transform(X_te_f)

        # Step C: Boruta stability selection strictly on training fold
        rf_boruta = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            class_weight="balanced",
            random_state=42 + fold_idx,
            n_jobs=-1,
        )
        boruta = BorutaPy(
            rf_boruta,
            n_estimators="auto",
            perc=95,
            max_iter=60,
            random_state=42 + fold_idx,
            verbose=0,
        )
        boruta.fit(X_tr_c, y_tr)
        sel_mask = boruta.support_ | boruta.support_weak_
        if sel_mask.sum() < 5:
            rf_boruta.fit(X_tr_c, y_tr)
            sel_mask = np.argsort(rf_boruta.feature_importances_)[::-1][:25]
        sel_cols = kept_cols[sel_mask]
        X_tr_sel = X_tr_c[:, sel_mask]
        X_te_sel = X_te_c[:, sel_mask]
        selected_feature_sets.append(set(sel_cols))

        # Step D: Fold-isolated StandardScaler + Elastic Net Logistic Regression
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_sel)
        X_te_s = scaler.transform(X_te_sel)
        clf = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=0.5,
            class_weight="balanced",
            max_iter=5000,
            random_state=42 + fold_idx,
        )
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        oof_probs[te_idx] = probs
        fold_auc = roc_auc_score(y_te, probs)
        fold_aucs.append(fold_auc)

        for feat, w in zip(sel_cols, clf.coef_[0]):
            if abs(w) > 1e-6:
                coef_records.append({"fold": fold_idx, "miRNA": feat, "weight": w})

        print(
            f"  [{mode}] Fold {fold_idx}: n_kept={len(kept_cols)}, "
            f"n_boruta={len(sel_cols)}, Test Batch={np.unique(b_te)}, "
            f"AUC={fold_auc:.4f}"
        )

    overall_auc = roc_auc_score(y, oof_probs)
    overall_prauc = average_precision_score(y, oof_probs)
    print(
        f"--> [{mode}] Mean Fold AUC: {np.mean(fold_aucs):.4f} +/- "
        f"{np.std(fold_aucs):.4f} | Pooled OOF AUC: {overall_auc:.4f} | "
        f"PR-AUC: {overall_prauc:.4f}"
    )
    return oof_probs, selected_feature_sets, pd.DataFrame(coef_records)


# ==============================================================================
# 4. TRAIN FINAL LOCKED MULTI-COHORT MODEL & EVALUATE ON UNSEEN EXTERNAL COHORTS
# ==============================================================================
def fit_final_locked_pipeline(
    X: pd.DataFrame, y: pd.Series, batch: pd.Series, feature_sets: list
):
    counts = Counter(feat for s in feature_sets for feat in s)
    consensus_features = sorted([f for f, c in counts.items() if c >= 3])
    if len(consensus_features) < 10:
        consensus_features = sorted([f for f, _ in counts.most_common(30)])

    print(
        f"\n=== FINAL LOCKED MULTI-COHORT SIGNATURE "
        f"({len(consensus_features)} consensus miRNAs) ==="
    )
    print(
        ", ".join(consensus_features[:20])
        + (" ..." if len(consensus_features) > 20 else "")
    )

    X_sub = X[consensus_features].values
    combat = StrictComBat(par_prior=True)
    X_comb = combat.fit_transform(X_sub, batch.values)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_comb)
    clf = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=0.5,
        C=0.5,
        class_weight="balanced",
        max_iter=5000,
        random_state=42,
    )
    clf.fit(X_scaled, y.values)

    return {
        "features": consensus_features,
        "combat": combat,
        "scaler": scaler,
        "model": clf,
        "training_batches": list(np.unique(batch.values)),
    }


def evaluate_external_cohort(
    name: str, X_ext: pd.DataFrame, y_ext: pd.Series, artifact: dict
):
    features = artifact["features"]
    clf = artifact["model"]
    aligned = pd.DataFrame(index=X_ext.index, columns=features, dtype=float)
    overlap = [f for f in features if f in X_ext.columns]
    aligned[overlap] = X_ext[overlap].values

    # Cross-platform harmonization: within-sample rank normalization -> feature z-score
    ranked = aligned[overlap].rank(axis=1, pct=True)
    z_ext = (ranked - ranked.mean(axis=0)) / ranked.std(axis=0).replace(0, 1.0)
    aligned[overlap] = z_ext.fillna(0.0)
    aligned = aligned.fillna(0.0)

    probs = clf.predict_proba(aligned.values)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y_ext, probs)
    prauc = average_precision_score(y_ext, probs)
    rec = recall_score(y_ext, preds)
    prec = precision_score(y_ext, preds, zero_division=0)
    f1 = f1_score(y_ext, preds, zero_division=0)
    acc = accuracy_score(y_ext, preds)
    cm = confusion_matrix(y_ext, preds).tolist()

    print(
        f"\n=== EXTERNAL ZERO-SHOT EVALUATION: {name} "
        f"(n={len(y_ext)}, overlap={len(overlap)}/{len(features)}) ==="
    )
    print(
        f"ROC-AUC: {auc:.4f} | PR-AUC: {prauc:.4f} | Recall: {rec:.4f} | "
        f"Precision: {prec:.4f} | F1: {f1:.4f} | Acc: {acc:.4f}"
    )
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")
    return {
        "auc": auc,
        "prauc": prauc,
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
    }


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parents[1]
    X_merged, y_merged, batch_merged = load_merged_cohorts(REPO_ROOT)

    print(
        "\n--- 1. Pooled Batch-Stratified 5-Fold CV "
        "(Fold-Isolated ComBat + Boruta + Elastic Net) ---"
    )
    oof_strat, feat_sets, coef_df = run_fold_isolated_cv(
        X_merged, y_merged, batch_merged, mode="stratified_kfold"
    )

    print(
        "\n--- 2. Strict Cross-Batch Generalization "
        "(Leave-One-Cohort-Out: 2020 <-> 2021) ---"
    )
    oof_lobo, _, _ = run_fold_isolated_cv(
        X_merged, y_merged, batch_merged, mode="leave_one_batch_out"
    )

    artifact = fit_final_locked_pipeline(
        X_merged, y_merged, batch_merged, feat_sets
    )
    out_model_path = REPO_ROOT / "models/harmonized_multicohort_model.joblib"
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_model_path)
    print(f"\nSaved locked harmonized artifact to: {out_model_path}")

    for ext_name, x_file, y_file in [
        (
            "GSE16658 (PBMC Microarray)",
            "data/processed/gse16658_X.csv",
            "data/processed/gse16658_y.csv",
        ),
        (
            "GSE72962 (Prefrontal Cortex sRNA-seq)",
            "data/processed/gse72962_X.csv",
            "data/processed/gse72962_y.csv",
        ),
    ]:
        xp, yp = REPO_ROOT / x_file, REPO_ROOT / y_file
        if xp.exists() and yp.exists():
            X_ext = pd.read_csv(xp, index_col=0)
            y_ext = pd.read_csv(yp, index_col=0).iloc[:, 0].astype(int)
            evaluate_external_cohort(ext_name, X_ext, y_ext, artifact)
        else:
            print(f"[Skip] {ext_name}: expected {x_file} and {y_file}")