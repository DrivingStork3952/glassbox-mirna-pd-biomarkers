import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"


import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

# ------------------------- config -------------------------
PROJECT_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PROCESSED_DIR = os.path.join(PROJECT_PATH, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_PATH, "models")
OUT_DIR = os.path.join(PROJECT_PATH, "results", "permutation_test_diagnostic")
os.makedirs(OUT_DIR, exist_ok=True)

DEPTH = 200_000           # rarefaction depth
RARE_SEEDS = [0, 1, 2]    # three independent rarefaction draws
N_PERMS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
N_SPLITS, N_REPEATS = 5, 3
BATCH = 50                # permutations per checkpoint
N_JOBS = -1               # all cores


# ------------------------- helpers -------------------------
def rarefy(counts_df, depth, seed):
    rng = np.random.default_rng(seed)
    ok = (counts_df.sum(axis=1) >= depth).values
    sub = counts_df.loc[ok]
    out = np.vstack([rng.multivariate_hypergeometric(row, depth) for row in sub.values])
    return pd.DataFrame(out, index=sub.index, columns=sub.columns), ok


def cv_mean_auc(logc_feat, y, model_template, cv_seed=42):
    """
    Matches diagnostic_model.joblib: unscaled log2(CPM + 1) on the 209 locked
    diagnostic_features, refitting an unfitted clone per CV fold.
    """
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=cv_seed)
    aucs = []
    for tr, te in cv.split(logc_feat, y):
        clf = clone(model_template)
        clf.fit(logc_feat[tr], y[tr])
        probs = clf.predict_proba(logc_feat[te])[:, 1]
        aucs.append(roc_auc_score(y[te], probs))
    return float(np.mean(aucs))


def run_perm(perm_id, logc_feat, y, model_template):
    rng = np.random.default_rng(10_000 + perm_id)
    return perm_id, cv_mean_auc(logc_feat, rng.permutation(y), model_template)


def evaluate_draw(label, counts_sub, y_sub, feat_cols, frozen_model, ax, t0):
    cpm = counts_sub.div(counts_sub.sum(axis=1), axis=0) * 1e6
    logc_feat = np.log2(cpm[feat_cols] + 1.0).values

    obs = cv_mean_auc(logc_feat, y_sub, frozen_model)
    print(
        f"\n[{label}] n={len(y_sub)} (PD {(y_sub==1).sum()}, HC {(y_sub==0).sum()}) | observed AUC {obs:.4f}",
        flush=True,
    )

    ckpt = os.path.join(OUT_DIR, f"null_diag_{label}.csv")
    done = set(pd.read_csv(ckpt)["perm_id"]) if os.path.exists(ckpt) else set()
    todo = [i for i in range(N_PERMS) if i not in done]

    for start in range(0, len(todo), BATCH):
        chunk = todo[start : start + BATCH]
        res = Parallel(n_jobs=N_JOBS)(
            delayed(run_perm)(i, logc_feat, y_sub, frozen_model) for i in chunk
        )
        pd.DataFrame(res, columns=["perm_id", "auc"]).to_csv(
            ckpt, mode="a", header=not os.path.exists(ckpt), index=False
        )
        n_done = len(done) + start + len(chunk)
        print(
            f"  {label}: {n_done}/{N_PERMS} permutations | {(time.time()-t0)/60:.1f} min elapsed",
            flush=True,
        )

    null = pd.read_csv(ckpt).drop_duplicates("perm_id")["auc"].values
    p = (1 + np.sum(null >= obs)) / (1 + len(null))

    ax.hist(null, bins=30, color="gray", edgecolor="black", alpha=0.8)
    ax.axvline(obs, color="red", lw=2, label=f"Observed {obs:.3f}")
    ax.set_title(f"{label} (p = {p:.4f}, N = {len(null)})")
    ax.set_xlabel("CV AUC under permuted labels")
    ax.legend()

    return {
        "cohort_draw": label,
        "n": len(y_sub),
        "observed_auc": obs,
        "n_perms": len(null),
        "null_mean": null.mean(),
        "null_sd": null.std(),
        "null_95th": np.percentile(null, 95),
        "null_max": null.max(),
        "p_value": p,
        "min_possible_p": 1 / (1 + len(null)),
    }


# ------------------------- main -------------------------
def main():
    X_raw = pd.read_csv(os.path.join(PROCESSED_DIR, "raw_counts.csv"), index_col=0)
    if X_raw.shape[0] > X_raw.shape[1] and X_raw.index.astype(str).str.startswith("hsa-").any():
        X_raw = X_raw.T

    y_raw = pd.read_csv(os.path.join(PROCESSED_DIR, "final_aligned_labels.csv"), header=None).iloc[:, -1]
    y = pd.to_numeric(y_raw, errors="coerce").dropna().values.astype(int)

    frozen_model = joblib.load(os.path.join(MODELS_DIR, "diagnostic_model.joblib"))
    feat_cols = list(joblib.load(os.path.join(MODELS_DIR, "diagnostic_features.joblib")))

    print("Loaded diagnostic_model:", frozen_model)
    print(f"Loaded {len(feat_cols)} diagnostic_features | X_raw shape: {X_raw.shape} | y len: {len(y)}")

    assert len(X_raw) == len(y), f"Sample count mismatch: X_raw={len(X_raw)} vs y={len(y)}"
    missing = [f for f in feat_cols if f not in X_raw.columns]
    assert not missing, f"Missing {len(missing)} features in raw_counts.csv: {missing[:5]}"

    counts = X_raw.round().astype(int)

    # Full unrarefied n=100 + 3 independent rarefaction draws at 200k depth
    draws = [("full_n100", counts, y)]
    for seed in RARE_SEEDS:
        c_r, ok = rarefy(counts, DEPTH, seed)
        draws.append((f"rare200k_seed{seed}", c_r, y[ok]))

    fig, axes = plt.subplots(1, len(draws), figsize=(5 * len(draws), 4), squeeze=False)
    rows = []
    t0 = time.time()

    for ax, (label, c_sub, y_sub) in zip(axes[0], draws):
        rows.append(evaluate_draw(label, c_sub, y_sub, feat_cols, frozen_model, ax, t0))

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "permutation_test_diagnostic.png"), dpi=200)
    print("\n", summary.round(4).to_string(index=False))
    print(f"\nFinished in {(time.time()-t0)/60:.1f} min. Files in: {OUT_DIR}")


if __name__ == "__main__":
    main()
