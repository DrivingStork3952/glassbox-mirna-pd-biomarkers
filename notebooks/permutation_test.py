import os
os.environ["OMP_NUM_THREADS"] = "1"        # one thread per worker, avoids CPU oversubscription
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score

# ------------------------- config -------------------------
PROJECT_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
PROCESSED_DIR = os.path.join(PROJECT_PATH, 'data', 'processed')
OUT_DIR = os.path.join(PROJECT_PATH, 'results', 'permutation_test')
os.makedirs(OUT_DIR, exist_ok=True)

DEPTH = 200_000           # rarefaction depth (same as your depth-control check)
RARE_SEEDS = [0, 1, 2]    # three independent rarefaction draws
N_PERMS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000   # python permutation_test.py 5  -> timing test
N_SPLITS, N_REPEATS = 5, 3
N_TOP = 200
C_REG = 0.05
BATCH = 50                # permutations per checkpoint
N_JOBS = -1               # all cores


# ------------------------- helpers -------------------------
def rarefy(counts_df, depth, seed):
    rng = np.random.default_rng(seed)
    ok = (counts_df.sum(axis=1) >= depth).values
    sub = counts_df.loc[ok]
    out = np.vstack([rng.multivariate_hypergeometric(row, depth) for row in sub.values])
    return pd.DataFrame(out, index=sub.index, columns=sub.columns), ok


def cv_mean_auc(cpm, logc, y, cv_seed=42):
    """Full leak-free pipeline: in-fold gene filter -> in-fold MAD top-k -> scaler -> logistic regression.
    Returns mean fold AUC. Used identically for the real labels and every permuted label set."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=cv_seed)
    aucs = []
    for tr, te in cv.split(logc, y):
        keep = np.where((cpm[tr] >= 1).sum(axis=0) >= max(5, int(0.1 * len(tr))))[0]
        Xtr, Xte = logc[tr][:, keep], logc[te][:, keep]
        med = np.median(Xtr, axis=0)
        mad = np.median(np.abs(Xtr - med), axis=0)
        top = np.argsort(-mad)[:N_TOP]
        sc = StandardScaler().fit(Xtr[:, top])
        clf = LogisticRegression(C=C_REG, max_iter=5000).fit(sc.transform(Xtr[:, top]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(Xte[:, top]))[:, 1]))
    return float(np.mean(aucs))


def run_perm(perm_id, cpm, logc, y):
    rng = np.random.default_rng(10_000 + perm_id)   # deterministic -> resumable and reproducible
    return perm_id, cv_mean_auc(cpm, logc, rng.permutation(y))


# ------------------------- main -------------------------
def main():
    X_raw = pd.read_csv(os.path.join(PROCESSED_DIR, 'raw_counts.csv'), index_col=0)
    y = np.loadtxt(os.path.join(PROCESSED_DIR, 'final_aligned_labels.csv'), delimiter=',').astype(int)
    counts = X_raw.round().astype(int)

    fig, axes = plt.subplots(1, len(RARE_SEEDS), figsize=(5 * len(RARE_SEEDS), 4), squeeze=False)
    rows = []
    t0 = time.time()

    for ax, seed in zip(axes[0], RARE_SEEDS):
        c_r, ok = rarefy(counts, DEPTH, seed)
        y_r = y[ok]
        cpm = (c_r.div(c_r.sum(axis=1), axis=0) * 1e6).values
        logc = np.log2(cpm + 1)
        obs = cv_mean_auc(cpm, logc, y_r)
        print(f'\n[draw {seed}] n={len(y_r)} (PD {(y_r==1).sum()}, HC {(y_r==0).sum()}) | observed AUC {obs:.3f}', flush=True)

        ckpt = os.path.join(OUT_DIR, f'null_draw{seed}.csv')
        done = set(pd.read_csv(ckpt)['perm_id']) if os.path.exists(ckpt) else set()
        todo = [i for i in range(N_PERMS) if i not in done]

        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            res = Parallel(n_jobs=N_JOBS)(delayed(run_perm)(i, cpm, logc, y_r) for i in chunk)
            pd.DataFrame(res, columns=['perm_id', 'auc']).to_csv(
                ckpt, mode='a', header=not os.path.exists(ckpt), index=False)
            n_done = len(done) + start + len(chunk)
            print(f'  draw {seed}: {n_done}/{N_PERMS} permutations | {(time.time()-t0)/60:.1f} min elapsed', flush=True)

        null = pd.read_csv(ckpt).drop_duplicates('perm_id')['auc'].values
        p = (1 + np.sum(null >= obs)) / (1 + len(null))
        rows.append({'draw': seed, 'n': len(y_r), 'observed_auc': obs, 'n_perms': len(null),
                     'null_mean': null.mean(), 'null_sd': null.std(), 'null_95th': np.percentile(null, 95),
                     'null_max': null.max(), 'p_value': p, 'min_possible_p': 1 / (1 + len(null))})
        ax.hist(null, bins=30, color='gray')
        ax.axvline(obs, color='red', lw=2, label=f'observed {obs:.3f}')
        ax.set_title(f'Rarefaction draw {seed}  (p = {p:.4f}, N = {len(null)})')
        ax.set_xlabel('CV AUC under permuted labels'); ax.legend()

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT_DIR, 'summary.csv'), index=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'permutation_test.png'), dpi=200)
    print('\n', summary.round(4).to_string(index=False))
    print(f'\nFinished in {(time.time()-t0)/60:.1f} min. Files in: {OUT_DIR}')


if __name__ == '__main__':
    main()