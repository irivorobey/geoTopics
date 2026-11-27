#!/usr/bin/env python3
"""
curve_fa_pipeline.py
====================
Descriptive factor-analysis pipeline for a table of curve features
(one row per curve / country, one column per feature).

Requires only: numpy, scipy, pandas, scikit-learn, matplotlib.

Quick start
-----------
    from curve_fa_pipeline import CurveFAPipeline

    pipe = CurveFAPipeline(feature_cols=[...])            # or None = all numeric columns
    pipe.fit(df_curve_stats, group_col="region",          # both optional
             length_col="curve_length")
    pipe.run_all("fa_output", n_sub=200)                  # all diagnostics -> CSV/PNG

    scores = pipe.scores_          # factor scores (regression method)
    blocks = pipe.block_index_     # transparent block indices (mean of oriented z-scores)

    # Validate the meaning of the axes with synthetic curves, using YOUR extractor
    # (a function: 1-D numpy array -> dict with the same feature names as df columns)
    rec, feat = pipe.simulate_validation(my_extractor)

What it does
------------
 1. Preprocessing     skew check, Yeo-Johnson on skewed columns, z-scoring.
 2. Suitability       Pearson/Spearman correlations, |r|>0.8 pairs, KMO/MSA, Bartlett, VIF.
 3. Number of axes    parallel analysis + Velicer MAP, and its bootstrap distribution.
 4. Descriptive fit   minres factor analysis (oblique promax by default), loadings, factor
                      correlations, communalities, Heywood check.
 5. Block indices     variables clustered on 1-|Spearman r|; index = mean of oriented z-scores.
                      (or pass your own named blocks).  Compared with the factor scores.
 6. Stability         random subsamples x noise levels, plus leave-one-group-out.  FA and PCA are
                      compared with rotation-invariant subspace similarity (principal angles)
                      and Tucker congruence after optimal axis matching.
 7. Confounds         Spearman correlation of features/scores with curve length (optional).
 8. Synthetic check   curves with known properties -> do the scores respond as the names claim?

The wording to use in a paper: "axes of covariation in the feature set" -- not "latent factors".
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment, minimize
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.preprocessing import PowerTransformer

HEYWOOD_TOL = 0.0051  # uniqueness bound is 0.005 in the optimiser


# ----------------------------------------------------------------------------
# Low-level numerics
# ----------------------------------------------------------------------------
def _corr(X: np.ndarray) -> np.ndarray:
    return np.corrcoef(X, rowvar=False)


def varimax(L: np.ndarray, q: int = 100, tol: float = 1e-8) -> np.ndarray:
    p, k = L.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(q):
        d_old = d
        Lam = L @ R
        u, s, vh = np.linalg.svd(L.T @ (Lam**3 - Lam @ np.diag(np.sum(Lam**2, axis=0)) / p))
        R = u @ vh
        d = s.sum()
        if d_old != 0 and d / d_old < 1 + tol:
            break
    return L @ R


def promax(L: np.ndarray, m: int = 4):
    """Return (pattern loadings, factor correlation matrix)."""
    Lv = varimax(L)
    target = Lv * np.abs(Lv) ** (m - 1)
    U = np.linalg.lstsq(Lv, target, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    return Lv @ U, np.linalg.inv(U.T @ U)


@dataclass
class FAFit:
    loadings: np.ndarray   # pattern loadings (p x k), rotated
    phi: np.ndarray        # factor correlations (k x k)
    uniq: np.ndarray       # uniquenesses (p,)
    weights: np.ndarray    # regression score weights (p x k): scores = Z @ weights
    heywood: bool


def _finalise(L, phi, R):
    """Order factors by explained variance, make column sums positive, build score weights."""
    ss = np.sum((L @ phi) * L, axis=0)
    order = np.argsort(ss)[::-1]
    L, phi = L[:, order], phi[np.ix_(order, order)]
    sign = np.where(L.sum(axis=0) < 0, -1.0, 1.0)
    L = L * sign
    phi = phi * np.outer(sign, sign)
    return L, phi


def fit_fa(X: np.ndarray, k: int, rotation: str | None = "promax") -> FAFit:
    """Minres factor analysis on the correlation matrix of X (psych::fa style)."""
    R = _corr(X)
    p = R.shape[0]
    smc = 1 - 1 / np.diag(np.linalg.pinv(R))
    psi0 = np.clip(1 - smc, 0.005, 1)

    def split(psi):
        S = R.copy()
        np.fill_diagonal(S, 1 - psi)
        w, V = np.linalg.eigh(S)
        idx = np.argsort(w)[::-1][:k]
        L = V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))
        return S, L

    def obj(psi):
        S, L = split(psi)
        return np.sum((S - L @ L.T) ** 2)

    res = minimize(obj, psi0, method="L-BFGS-B", bounds=[(0.005, 1.0)] * p)
    psi = res.x
    _, L = split(psi)
    L = L * np.where(L.sum(axis=0) < 0, -1.0, 1.0)

    if k == 1 or rotation is None:
        phi = np.eye(k)
    elif rotation == "varimax":
        L, phi = varimax(L), np.eye(k)
    elif rotation == "promax":
        L, phi = promax(L)
    else:
        raise ValueError("rotation must be 'promax', 'varimax' or None")
    L, phi = _finalise(L, phi, R)
    W = np.linalg.pinv(R) @ (L @ phi)  # Thurstone regression scores
    return FAFit(L, phi, psi, W, bool(np.any(psi <= HEYWOOD_TOL)))


def pca_loadings(X: np.ndarray, k: int, rotation: str | None = "promax") -> np.ndarray:
    w, V = np.linalg.eigh(_corr(X))
    idx = np.argsort(w)[::-1][:k]
    L = V[:, idx] * np.sqrt(w[idx])
    if k > 1 and rotation == "promax":
        L, phi = promax(L)
        L, _ = _finalise(L, phi, None)
    elif k > 1 and rotation == "varimax":
        L = varimax(L)
    return L


def parallel_analysis(X, n_iter=300, quantile=95, rng=None):
    rng = rng or np.random.default_rng(0)
    n, p = X.shape
    obs = np.sort(np.linalg.eigvalsh(_corr(X)))[::-1]
    sims = np.empty((n_iter, p))
    for i in range(n_iter):
        sims[i] = np.sort(np.linalg.eigvalsh(_corr(rng.standard_normal((n, p)))))[::-1]
    thr = np.percentile(sims, quantile, axis=0)
    below = np.where(obs <= thr)[0]
    k = int(below[0]) if len(below) else p
    return k, obs, thr


def velicer_map(R: np.ndarray):
    p = R.shape[0]
    w, V = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1]
    w, V = w[idx], V[:, idx]
    vals = []
    for m in range(p - 1):
        if m == 0:
            C = R.copy()
        else:
            A = V[:, :m] * np.sqrt(w[:m])
            C = R - A @ A.T
        d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
        P = C / np.outer(d, d)
        off = P[~np.eye(p, dtype=bool)]
        vals.append(np.mean(off**2))
    return int(np.argmin(vals)), np.array(vals)


def principal_cosines(A, B):
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    return np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0, 1)


def matched_congruence(A, B):
    An = A / np.linalg.norm(A, axis=0)
    Bn = B / np.linalg.norm(B, axis=0)
    phi = An.T @ Bn
    r, c = linear_sum_assignment(-np.abs(phi))
    return np.abs(phi[r, c])


def kmo_msa(R):
    Ri = np.linalg.pinv(R)
    P = -Ri / np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    np.fill_diagonal(P, 0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0)
    r2, p2 = (R0**2).sum(0), (P**2).sum(0)
    return r2.sum() / (r2.sum() + p2.sum()), r2 / (r2 + p2)


def max_identified_k(p: int) -> int:
    k = 1
    while ((p - (k + 1)) ** 2 - (p + k + 1)) / 2 >= 0:
        k += 1
    return k


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
class CurveFAPipeline:
    def __init__(self, feature_cols=None, blocks: dict | None = None, block_signs: dict | None = None,
                 k: int | None = None, rotation: str | None = "promax",
                 transform_skew: bool = True, skew_thr: float = 1.0,
                 high_corr: float = 0.8, random_state: int = 0):
        """
        blocks       optional {"name": [feature, ...]} to define blocks yourself
                     (e.g. {"frequent_changes": [...], "sudden_changes": [...]}).
                     Default: data-driven clustering of the features into k blocks.
        block_signs  optional {feature: +1/-1} to override the automatic orientation.
        k            number of axes; default = parallel analysis (capped at the identifiable maximum).
        """
        self.feature_cols = feature_cols
        self.blocks_user = blocks
        self.block_signs_user = block_signs or {}
        self.k = k
        self.rotation = rotation
        self.transform_skew = transform_skew
        self.skew_thr = skew_thr
        self.high_corr = high_corr
        self.rng = np.random.default_rng(random_state)
        self.random_state = random_state

    # ---------- preprocessing ----------
    def _fit_prep(self, X: pd.DataFrame):
        self.pt_, rows = {}, []
        Xt = X.copy()
        for c in X.columns:
            sk = stats.skew(X[c])
            use = self.transform_skew and abs(sk) > self.skew_thr
            if use:
                pt = PowerTransformer(method="yeo-johnson", standardize=False)
                Xt[c] = pt.fit_transform(X[[c]]).ravel()
                self.pt_[c] = pt
            rows.append({"feature": c, "skew_raw": sk, "skew_after": stats.skew(Xt[c]), "yeo_johnson": use})
        self.mu_, self.sd_ = Xt.mean(), Xt.std(ddof=0)
        self.skew_table_ = pd.DataFrame(rows).set_index("feature")

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = X[self.cols_].astype(float).copy()
        for c, pt in self.pt_.items():
            Xt[c] = pt.transform(Xt[[c]]).ravel()
        return (Xt - self.mu_) / self.sd_

    # ---------- main fit ----------
    def fit(self, df: pd.DataFrame, group_col: str | None = None, length_col: str | None = None):
        self.group_col, self.length_col = group_col, length_col
        cols = self.feature_cols or [c for c in df.select_dtypes("number").columns
                                     if c not in (group_col, length_col)]
        X = df[cols].replace([np.inf, -np.inf], np.nan)
        keep = X.notna().all(axis=1)
        if (~keep).any():
            warnings.warn(f"Dropping {(~keep).sum()} rows with missing/infinite features.")
        X = X[keep]
        const = X.columns[X.std() == 0]
        if len(const):
            warnings.warn(f"Dropping constant features: {list(const)}")
            X = X.drop(columns=const)
        self.cols_ = list(X.columns)
        self.df_ = df.loc[X.index]
        self._fit_prep(X)
        self.Z_ = self.transform_features(X)
        self.n_, self.p_ = self.Z_.shape

        self.suitability_ = self._suitability()
        k_pa, obs, thr = parallel_analysis(self.Z_.values, rng=self.rng)
        k_map, map_vals = velicer_map(_corr(self.Z_.values))
        self.pa_ = {"k_parallel": k_pa, "k_map": k_map, "eigenvalues": obs, "pa_threshold": thr, "map": map_vals}
        kmax = max_identified_k(self.p_)
        k = self.k or max(k_pa, 1)
        if k > kmax:
            warnings.warn(f"k={k} exceeds the identifiable maximum {kmax} for p={self.p_}; using {kmax}.")
            k = kmax
        self.k_ = k
        if self.p_ < 6:
            warnings.warn(f"Only {self.p_} features: factor analysis is barely identified (max k={kmax}); "
                          "treat the results as purely descriptive.")

        self.fa_ = fit_fa(self.Z_.values, self.k_, self.rotation)
        self._define_blocks()
        self._align_factors_to_blocks()
        return self

    # ---------- suitability ----------
    def _suitability(self):
        Z = self.Z_
        P, S = Z.corr(), Z.corr(method="spearman")
        R = P.values
        kmo, msa = kmo_msa(R)
        det = np.linalg.det(R)
        chi2 = -(self.n_ - 1 - (2 * self.p_ + 5) / 6) * np.log(max(det, 1e-300))
        dof = self.p_ * (self.p_ - 1) / 2
        pairs = [(a, b, P.loc[a, b], S.loc[a, b]) for i, a in enumerate(Z.columns)
                 for b in Z.columns[i + 1:] if abs(P.loc[a, b]) > self.high_corr or abs(S.loc[a, b]) > self.high_corr]
        return {
            "pearson": P, "spearman": S,
            "max_abs_pearson_minus_spearman": float(np.abs(P - S).values.max()),
            "high_corr_pairs": pd.DataFrame(pairs, columns=["a", "b", "pearson", "spearman"]),
            "kmo_overall": kmo,
            "msa": pd.Series(msa, index=Z.columns),
            "bartlett_chi2": chi2, "bartlett_dof": dof, "bartlett_p": float(stats.chi2.sf(chi2, dof)),
            "vif": pd.Series(np.diag(np.linalg.pinv(R)), index=Z.columns),
            "determinant": det,
        }

    # ---------- blocks ----------
    def _define_blocks(self):
        Z = self.Z_
        if self.blocks_user:
            blocks = {n: [f for f in fs if f in Z.columns] for n, fs in self.blocks_user.items()}
        else:
            S = Z.corr(method="spearman").values
            D = 1 - np.abs(S)
            np.fill_diagonal(D, 0)
            if self.k_ == 1 or self.p_ < 3:
                lab = np.ones(self.p_, int)
            else:
                lab = fcluster(linkage(squareform(D, checks=False), "average"), self.k_, "maxclust")
            blocks = {}
            for b in sorted(set(lab)):
                blocks[f"block_{len(blocks) + 1}"] = [c for c, l in zip(Z.columns, lab) if l == b]
        signs = {}
        for name, feats in blocks.items():
            if len(feats) == 1:
                signs[feats[0]] = 1.0
                continue
            w, V = np.linalg.eigh(Z[feats].corr().values)
            v = V[:, -1]
            if v[np.argmax(np.abs(v))] < 0:
                v = -v
            for f, s in zip(feats, v):
                signs[f] = 1.0 if s >= 0 else -1.0
        signs.update(self.block_signs_user)
        self.blocks_, self.signs_ = blocks, signs
        raw = self._raw_block_index(Z)
        self.bmu_, self.bsd_ = raw.mean(), raw.std(ddof=0)
        self.block_index_ = (raw - self.bmu_) / self.bsd_

    def _raw_block_index(self, Z):
        return pd.DataFrame({n: (Z[fs] * pd.Series({f: self.signs_[f] for f in fs})).mean(axis=1)
                             for n, fs in self.blocks_.items()})

    def _align_factors_to_blocks(self):
        fa, k = self.fa_, self.k_
        self.flip_ = np.ones(k)
        raw = self.Z_.values @ fa.weights
        C = np.array([[np.corrcoef(raw[:, i], self.block_index_[b])[0, 1] for b in self.block_index_] for i in range(k)])
        r, c = linear_sum_assignment(-np.abs(C))
        for i, j in zip(r, c):
            if C[i, j] < 0:
                self.flip_[i] = -1
        F = np.diag(self.flip_)
        fa.loadings, fa.weights, fa.phi = fa.loadings @ F, fa.weights @ F, F @ fa.phi @ F
        self.scores_ = pd.DataFrame(self.Z_.values @ fa.weights, index=self.Z_.index,
                                    columns=[f"factor_{i + 1}" for i in range(k)])
        self.score_block_corr_ = pd.DataFrame(
            [[np.corrcoef(self.scores_[f], self.block_index_[b])[0, 1] for b in self.block_index_] for f in self.scores_],
            index=self.scores_.columns, columns=self.block_index_.columns)
        r, c = linear_sum_assignment(-np.abs(self.score_block_corr_.values))
        self.score_block_match_ = pd.DataFrame({
            "factor": self.scores_.columns[r], "best_matching_block": self.block_index_.columns[c],
            "corr": self.score_block_corr_.values[r, c]})

    def transform(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """Block indices + factor scores for new rows (using the fitted preprocessing)."""
        Z = self.transform_features(df_new)
        blocks = (self._raw_block_index(Z) - self.bmu_) / self.bsd_
        scores = pd.DataFrame(Z.values @ self.fa_.weights, index=Z.index, columns=self.scores_.columns)
        return pd.concat([blocks, scores], axis=1)

    # ---------- reports ----------
    def loadings_table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.fa_.loadings, index=self.cols_, columns=self.scores_.columns)
        t["communality"] = 1 - self.fa_.uniq
        t["uniqueness"] = self.fa_.uniq
        return t

    def factor_correlations(self) -> pd.DataFrame:
        return pd.DataFrame(self.fa_.phi, index=self.scores_.columns, columns=self.scores_.columns)

    def blocks_table(self) -> pd.DataFrame:
        return pd.DataFrame([(b, f, self.signs_[f]) for b, fs in self.blocks_.items() for f in fs],
                            columns=["block", "feature", "sign"])

    # ---------- stability ----------
    def _compare_fits(self, Xs, ref_fa, ref_pca, rows, extra):
        k = self.k_
        try:
            f = fit_fa(Xs, k, self.rotation)
            Lp = pca_loadings(Xs, k, self.rotation)
        except Exception:
            return
        k_pa = parallel_analysis(Xs, n_iter=60, rng=self.rng)[0]
        for method, L, ref, hey in (("FA", f.loadings, ref_fa, f.heywood), ("PCA", Lp, ref_pca, False)):
            cos, cong = principal_cosines(L, ref), matched_congruence(L, ref)
            rows.append({**extra, "method": method, "mean_cos": cos.mean(), "min_cos": cos.min(),
                         "mean_congruence": cong.mean(), "min_congruence": cong.min(),
                         "k_parallel": k_pa, "heywood": hey})

    def stability(self, n_sub=200, frac=0.7, noise_levels=(0.0, 0.25, 0.5)):
        """Random subsamples x noise (sd of added Gaussian noise, in units of each z-scored feature)."""
        Z = self.Z_.values
        ref_fa, ref_pca = self.fa_.loadings, pca_loadings(Z, self.k_, self.rotation)
        rows = []
        for sigma in noise_levels:
            for b in range(n_sub):
                idx = self.rng.choice(self.n_, int(frac * self.n_), replace=False)
                Xs = Z[idx] + sigma * self.rng.standard_normal((len(idx), self.p_))
                self._compare_fits(Xs, ref_fa, ref_pca, rows, {"noise": sigma, "rep": b})
        raw = pd.DataFrame(rows)
        q05 = lambda s: s.quantile(0.05)
        summ = raw.groupby(["noise", "method"]).agg(
            median_mean_cos=("mean_cos", "median"), q05_mean_cos=("mean_cos", q05),
            median_min_cos=("min_cos", "median"), q05_min_cos=("min_cos", q05),
            median_congruence=("mean_congruence", "median"), q05_congruence=("mean_congruence", q05),
            frac_k_equals_fit=("k_parallel", lambda s: float((s == self.k_).mean())),
            frac_heywood=("heywood", "mean")).reset_index()
        return raw, summ

    def leave_one_group_out(self, min_group=3):
        if not self.group_col:
            return None
        g = self.df_[self.group_col].values
        Z = self.Z_.values
        ref_fa, ref_pca = self.fa_.loadings, pca_loadings(Z, self.k_, self.rotation)
        rows = []
        for name in pd.unique(g):
            if (g == name).sum() < min_group:
                continue
            self._compare_fits(Z[g != name], ref_fa, ref_pca, rows, {"left_out": name, "n_left_out": int((g == name).sum())})
        return pd.DataFrame(rows)

    def confound_table(self):
        if not self.length_col:
            return None
        L = self.df_[self.length_col]
        if L.nunique() < 2:
            warnings.warn(f"'{self.length_col}' is constant; confound check skipped.")
            return None
        allv = pd.concat([self.Z_, self.block_index_, self.scores_], axis=1)
        return pd.Series({c: stats.spearmanr(allv[c], L).statistic for c in allv}, name=f"spearman_vs_{self.length_col}")

    # ---------- synthetic validation ----------
    def simulate_validation(self, extractor, n_per=30, length=600, seed=1,
                            sweeps: dict | None = None):
        """
        Generate curves with ONE known property varied at a time, extract features with YOUR extractor,
        push them through the fitted pipeline and report Spearman(score, true parameter).
        Returns (recovery_table, features_table).  Read: each sweep should light up the block whose
        name you claim, and ideally only that one.
        """
        rng = np.random.default_rng(seed)
        sweeps = sweeps or DEFAULT_SWEEPS
        feats, truth = [], []
        for name, (param, levels, defaults) in sweeps.items():
            for lv in levels:
                for _ in range(n_per):
                    kw = {**defaults, param: lv}
                    try:
                        f = extractor(make_curve(rng, length=length, **kw))
                    except Exception:
                        continue
                    feats.append(f)
                    truth.append({"sweep": name, "truth": SWEEP_SIGN.get(name, 1) * lv})
        F = pd.DataFrame(feats)
        T = pd.DataFrame(truth)
        missing = set(self.cols_) - set(F.columns)
        if missing:
            raise ValueError(f"extractor must return all pipeline features; missing {sorted(missing)}")
        ok = F[self.cols_].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        F, T = F[ok].reset_index(drop=True), T[ok].reset_index(drop=True)
        out = self.transform(F)
        rec = {}
        for name in T["sweep"].unique():
            m = T["sweep"] == name
            rec[name] = {c: stats.spearmanr(out.loc[m, c], T.loc[m, "truth"]).statistic for c in out.columns}
        rec = pd.DataFrame(rec).T
        raw_rec = pd.DataFrame({name: {c: stats.spearmanr(F.loc[T["sweep"] == name, c], T.loc[T["sweep"] == name, "truth"]).statistic
                                       for c in self.cols_} for name in T["sweep"].unique()}).T
        self.sim_features_ = pd.concat([T, F], axis=1)
        self.sim_recovery_raw_features_ = raw_rec
        return rec, raw_rec

    # ---------- everything ----------
    def run_all(self, outdir="fa_output", n_sub=200, frac=0.7, noise_levels=(0.0, 0.25, 0.5), plots=True):
        out = Path(outdir)
        out.mkdir(parents=True, exist_ok=True)
        s = self.suitability_
        pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)

        def save(df, name, index=True):
            df.to_csv(out / f"{name}.csv", index=index)

        print(f"\n=== DATA: n={self.n_}, p={self.p_}, k used={self.k_} (identifiable max {max_identified_k(self.p_)}) ===")
        print("\n--- Skewness / transformation ---\n", self.skew_table_)
        print("\n--- Suitability ---")
        print(f"KMO overall = {s['kmo_overall']:.3f}  (<0.5 unacceptable, 0.6-0.7 mediocre, >0.8 good)")
        print(f"Bartlett chi2 = {s['bartlett_chi2']:.1f}, p = {s['bartlett_p']:.3g};  determinant = {s['determinant']:.4g}")
        print(f"max |Pearson - Spearman| = {s['max_abs_pearson_minus_spearman']:.3f}  (large => outliers drive correlations)")
        print("MSA / VIF per feature:\n", pd.DataFrame({"MSA": s["msa"], "VIF": s["vif"]}))
        print(f"Pairs with |r| > {self.high_corr}:\n", s["high_corr_pairs"] if len(s["high_corr_pairs"]) else "none")
        print(f"\n--- Number of axes --- parallel analysis: {self.pa_['k_parallel']}   Velicer MAP: {self.pa_['k_map']}")
        print("eigenvalues:", np.round(self.pa_["eigenvalues"], 2))
        print("PA 95% thr :", np.round(self.pa_["pa_threshold"], 2))
        lt = self.loadings_table()
        print("\n--- Loadings (pattern matrix) ---\n", lt)
        print("\n--- Factor correlations ---\n", self.factor_correlations())
        if self.fa_.heywood:
            print("WARNING: Heywood case (uniqueness at lower bound) in the full-sample fit.")
        print("\n--- Blocks ---\n", self.blocks_table())
        print("\n--- Factor scores vs block indices (correlations) ---\n", self.score_block_corr_)
        print(self.score_block_match_)

        save(s["pearson"], "corr_pearson"); save(s["spearman"], "corr_spearman")
        save(lt, "loadings"); save(self.factor_correlations(), "factor_correlations")
        save(self.blocks_table(), "blocks", index=False)
        save(pd.concat([self.scores_, self.block_index_], axis=1), "scores_and_block_indices")
        save(self.skew_table_, "skew_table")
        save(pd.DataFrame({"eigenvalue": self.pa_["eigenvalues"], "pa_95pct": self.pa_["pa_threshold"]}), "parallel_analysis")

        raw, summ = self.stability(n_sub, frac, noise_levels)
        print(f"\n--- Stability: {n_sub} subsamples of {frac:.0%} x noise levels ---")
        print("mean_cos = mean cosine of principal angles between k-dim subspaces (1 = identical subspace)")
        print(summ)
        save(raw, "stability_raw", index=False); save(summ, "stability_summary", index=False)
        print("\nSelected k in subsamples (parallel analysis), by noise level:")
        print(raw[raw.method == "FA"].groupby("noise")["k_parallel"].value_counts(normalize=True).unstack(fill_value=0))

        logo = self.leave_one_group_out()
        if logo is not None:
            print(f"\n--- Leave-one-{self.group_col}-out (hardest test: whole groups removed) ---")
            piv = logo.pivot_table(index=["left_out", "n_left_out"], columns="method", values="mean_cos")
            print(piv)
            save(logo, "leave_one_group_out", index=False)
        conf = self.confound_table()
        if conf is not None:
            print(f"\n--- Spearman correlation with {self.length_col} (large |r| => possible artefact) ---\n", conf)
            save(conf.to_frame(), "length_confound")
        if plots:
            self._plots(out, raw)
        print(f"\nSaved tables/plots to {out.resolve()}")
        return {"stability_summary": summ, "loadings": lt}

    def _plots(self, out, raw):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        S = self.suitability_["spearman"]
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(S.values, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(self.p_), S.columns, rotation=90); ax.set_yticks(range(self.p_), S.index)
        fig.colorbar(im); ax.set_title("Spearman correlations"); fig.tight_layout()
        fig.savefig(out / "corr_spearman.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(1, self.p_ + 1)
        ax.plot(x, self.pa_["eigenvalues"], "o-", label="observed")
        ax.plot(x, self.pa_["pa_threshold"], "s--", label="parallel-analysis 95%")
        ax.set_xlabel("component"); ax.set_ylabel("eigenvalue"); ax.legend(); fig.tight_layout()
        fig.savefig(out / "parallel_analysis.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        noises = sorted(raw["noise"].unique())
        for i, m in enumerate(("FA", "PCA")):
            data = [raw[(raw.noise == n) & (raw.method == m)]["mean_cos"] for n in noises]
            bp = ax.boxplot(data, positions=np.arange(len(noises)) * 3 + i, widths=0.8, patch_artist=True)
            for patch in bp["boxes"]:
                patch.set_facecolor("tab:blue" if m == "FA" else "tab:orange")
        ax.set_xticks(np.arange(len(noises)) * 3 + 0.5, [f"noise={n}" for n in noises])
        ax.set_ylabel("mean cos(principal angles)"); ax.set_title("Subspace stability: FA (blue) vs PCA (orange)")
        fig.tight_layout(); fig.savefig(out / "stability_fa_vs_pca.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# Synthetic curves + a STAND-IN feature extractor (replace with your own!)
# ----------------------------------------------------------------------------
def make_curve(rng, length=600, n_bumps=8, amp=1.0, width_frac=0.12, dominant=1.0, jitter=0.0, noise=0.02):
    """Sum of Gaussian bumps. width_frac = sigma as a fraction of the nominal peak spacing."""
    spacing = length / n_bumps
    centers = (np.arange(n_bumps) + 0.5) * spacing + jitter * spacing * rng.uniform(-0.5, 0.5, n_bumps)
    amps = np.full(n_bumps, float(amp))
    amps[rng.integers(n_bumps)] *= dominant
    sigma = max(width_frac * spacing, 1.0)
    t = np.arange(length)[:, None]
    y = (amps * np.exp(-0.5 * ((t - centers) / sigma) ** 2)).sum(axis=1)
    return y + noise * rng.standard_normal(length)


DEFAULT_SWEEPS = {
    # name: (parameter varied, levels, fixed defaults for the other parameters)
    "frequency (n_bumps)":   ("n_bumps", [3, 6, 12, 24, 48], {"width_frac": 0.12}),
    "amplitude":             ("amp", [0.5, 1, 2, 4, 8], {}),
    "dominance (one bump x)": ("dominant", [1, 2, 4, 8, 16], {}),
    "sharpness (1/width)":   ("width_frac", [0.4, 0.2, 0.1, 0.05, 0.025], {}),
    "irregularity (jitter)": ("jitter", [0, 0.5, 1, 1.5, 2], {}),
}
# truth = level, except sharpness: width_frac shrinks along the sweep, so flip the sign
SWEEP_SIGN = {"sharpness (1/width)": -1}


def toy_extractor(y: np.ndarray) -> dict:
    """STAND-IN with the same feature NAMES as the example set -- NOT your definitions.
    Use it only to test the code; pass your real extractor to simulate_validation()."""
    from scipy.signal import find_peaks, peak_widths
    y = np.asarray(y, float)
    n = len(y)
    span = np.ptp(y)
    peaks, props = find_peaks(y, prominence=0.1 * span)
    if len(peaks) == 0:
        return {}
    prom = props["prominences"]
    w = prom / prom.sum()
    left = np.maximum(peaks - props["left_bases"], 1)
    widths = peak_widths(y, peaks, rel_height=0.5)[0]
    return {
        "mean_variation": np.abs(np.diff(y)).mean(),
        "normalised_integral": (y - y.min()).mean(),
        "normalised_n_peaks": len(peaks) / n * 100,
        "normalised_effective_n_peaks": 1 / np.sum(w**2) / n * 100,
        "max_prominence": prom.max(),
        "top_peak_share": w.max(),
        "weighted_peak_sharpness_left": np.sum(w * n / left) / n,
        "weighted_half_width": np.sum(w * widths) / n,
        "weighted_slope": np.sum(w * prom / left),
        "weighted_period": (np.mean(np.diff(peaks)) / n) if len(peaks) > 1 else 1.0,
    }


def make_demo_corpus(n=160, length=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kw = dict(n_bumps=int(rng.integers(3, 40)), amp=float(np.exp(rng.normal(0, 0.8))),
                  width_frac=float(rng.uniform(0.03, 0.3)), dominant=float(np.exp(rng.exponential(0.6))),
                  jitter=float(rng.uniform(0, 2)))
        f = toy_extractor(make_curve(rng, length=length, **kw))
        if f:
            rows.append({**f, "region": f"R{i % 8}", "curve_length": length})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        df = make_demo_corpus()
        pipe = CurveFAPipeline(feature_cols=list(toy_extractor(make_curve(np.random.default_rng(0))).keys()))
        pipe.fit(df, group_col="region", length_col="curve_length")
        pipe.run_all("fa_demo_output", n_sub=60)
        rec, raw = pipe.simulate_validation(toy_extractor, n_per=15)
        print("\n=== Synthetic validation: Spearman(score, true parameter) ===\n", rec.round(2))
        print("\nSame, raw features:\n", raw.round(2))
    else:
        print(__doc__)