"""PCA analysis of the anonymised V1-V28 components.

The data owner released V1-V28 as principal components of the confidential raw features. This module
checks that claim (components uncorrelated, variances decreasing), shows how fraud separates in the
component space, and tests whether keeping only the highest-variance components (the usual PCA
dimensionality reduction) would preserve the fraud signal.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from . import config
from mltoolkit.utils import ensure_dir


def variance_profile(X: pd.DataFrame) -> pd.DataFrame:
    """Variance of each V component, its share of the total and the cumulative share."""
    var = X[config.PCA_FEATURES].var()
    out = pd.DataFrame({"variance": var, "share": var / var.sum()})
    out["cumulative_share"] = out["share"].cumsum()
    out["max_abs_corr_with_other_V"] = X[config.PCA_FEATURES].corr().abs().where(
        ~np.eye(len(config.PCA_FEATURES), dtype=bool)).max()
    return out


def plot_variance_profile(profile: pd.DataFrame, relevance: pd.Series, path) -> Path:
    """Variance share (what PCA keeps) next to |correlation with fraud| (what the model needs)."""
    fig, ax1 = plt.subplots(figsize=(11, 3.8))
    idx = np.arange(len(profile))
    ax1.bar(idx - 0.2, profile["share"], width=0.4, color="#8fb3d9", label="share of total variance")
    ax1.plot(idx, profile["cumulative_share"], color="#2f5d8a", marker=".", label="cumulative variance share")
    ax1.set_ylabel("variance share")
    ax2 = ax1.twinx()
    ax2.bar(idx + 0.2, relevance.reindex(profile.index), width=0.4, color="#e3a07a", label="|corr| with fraud")
    ax2.set_ylabel("|Pearson r| with Class")
    ax1.set_xticks(idx, profile.index, rotation=90)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=8, ncol=3)
    ax1.set_title("V1-V28: variance (PCA order) vs relevance to fraud")
    fig.tight_layout()
    return _save(fig, path)


def plot_projection(X: pd.DataFrame, y: pd.Series, path, max_legit: int = 20000,
                    random_state: int = config.RANDOM_STATE) -> Path:
    """Left: first two principal components of the robust-scaled features (unsupervised view).
    Right: the two V components most correlated with fraud (V14, V17)."""
    rng = np.random.default_rng(random_state)
    legit_idx = np.flatnonzero(y.to_numpy() == 0)
    keep = np.concatenate([rng.choice(legit_idx, min(max_legit, len(legit_idx)), replace=False),
                           np.flatnonzero(y.to_numpy() == 1)])
    Xs, ys = X.iloc[keep], y.iloc[keep].to_numpy()
    Z = PCA(n_components=2, random_state=random_state).fit_transform(
        RobustScaler().fit_transform(Xs[config.PCA_FEATURES + ["Amount"]]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (a, b, title) in zip(axes, [(Z[:, 0], Z[:, 1], "PCA of scaled features: PC1 vs PC2"),
                                         (Xs["V14"].to_numpy(), Xs["V17"].to_numpy(), "Most fraud-relevant: V14 vs V17")]):
        ax.scatter(a[ys == 0], b[ys == 0], s=3, alpha=0.25, color="#8fb3d9", label=f"legitimate (sample of {(ys == 0).sum():,})")
        ax.scatter(a[ys == 1], b[ys == 1], s=9, alpha=0.8, color="#c8553d", label=f"fraud ({(ys == 1).sum()})")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return _save(fig, path)


def pr_auc_by_components(X: pd.DataFrame, y: pd.Series, ks=(2, 5, 10, 15, 20, 28), folds: int = 3,
                         random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """CV PR-AUC of a class-weighted logistic regression using the first k components (by variance,
    i.e. classic PCA truncation) versus the k components most correlated with fraud."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=random_state)
    rows = []
    for k in ks:
        by_variance = config.PCA_FEATURES[:k]
        scores = {"by_variance": [], "by_relevance": []}
        for tr, va in cv.split(X, y):
            relevance = X.iloc[tr][config.PCA_FEATURES].corrwith(y.iloc[tr]).abs().sort_values(ascending=False)
            for label, cols in (("by_variance", by_variance), ("by_relevance", list(relevance.index[:k]))):
                model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
                model.fit(X.iloc[tr][cols], y.iloc[tr])
                scores[label].append(average_precision_score(y.iloc[va], model.predict_proba(X.iloc[va][cols])[:, 1]))
        rows.append({"k": k, "pr_auc_first_k_by_variance": np.mean(scores["by_variance"]),
                     "pr_auc_top_k_by_fraud_correlation": np.mean(scores["by_relevance"])})
    return pd.DataFrame(rows).set_index("k")


def _save(fig, path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path
