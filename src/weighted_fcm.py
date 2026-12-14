"""Feature-weighted fuzzy c-means with one weight vector shared by all clusters.

The method adapts the variable weighting of Huang, Ng, Rong and Li (2005),
proposed for k-means, to fuzzy c-means (Bezdek, 1981) by weighting each
transaction's contribution with its membership degree raised to m. Missing
values are handled with the partial distance strategy of Hathaway and Bezdek
(2001): they are left out of every distance and every sum.

Notation: i indexes transactions, k clusters (k = 1..c), j input columns;
m > 1 is the fuzzifier and beta > 1 the weight exponent. M_ij = 1 if x_ij is
observed and 0 if it is missing, and rho_j is the share of training rows in
which column j is observed.

Objective (minimised):
    J(U, V, w) = sum_i sum_k u_ik^m sum_j w_j^beta (M_ij / rho_j) (x_ij - v_kj)^2
subject to
    sum_k u_ik = 1 for every transaction i,  sum_j w_j = 1,  w_j >= 0.

Without missing values M_ij = 1 and rho_j = 1, and J is the objective of the
fully observed method. Dividing by rho_j gives every column the same expected
contribution however often it is observed; without it a column observed in
only 20% of the rows would have a dispersion about five times smaller and
would receive a high weight for that reason alone.

Alternating updates (each step minimises J with the other two fixed):
    distances    d_ik = sum_j w_j^beta (M_ij / rho_j) (x_ij - v_kj)^2
    memberships  u_ik = 1 / sum_l (d_ik / d_il)^(1 / (m - 1))
    centres      v_kj = sum_i u_ik^m M_ij x_ij / sum_i u_ik^m M_ij
    weights      w_j  = 1 / sum_t ((D_j + a) / (D_t + a))^(1 / (beta - 1)),
                 D_j  = (1 / rho_j) sum_k sum_i u_ik^m M_ij (x_ij - v_kj)^2
Columns with a small within-cluster dispersion D_j receive a large weight.

Zero and near-zero dispersion (the constant a):
    In the original W-k-means a column with D_j = 0 gets weight zero, and a
    column with a very small D_j takes almost all of the weight. Discrete
    columns (indicators, codes) can be split perfectly by the clusters, which
    drives their D_j to zero and lets a single column dominate the distance.
    Following the remedy of Huang's group, as described by de Amorim (2016),
    a constant a equal to the average dispersion of all columns is added to
    every D_j (dispersion_offset="mean"). dispersion_offset=0 gives the
    unregularised update for comparison.

Because all clusters share one weight vector, the weights give a single
ranking of the input columns directly. The fitted centres, weights and
observed shares are kept fixed when memberships are computed for the
validation and test periods (predict_memberships).

Upper bound on the fuzzifier:
    If m is too large for the data, the grand mean becomes a stable fixed point:
    all centres collapse onto the mean and every membership equals 1/c
    (Yu, Cheng and Huang, 2004; Wu, 2012). With
        C_X = (1/n) sum_i (x_i - xbar)(x_i - xbar)^T / ||x_i - xbar||^2
    the grand mean is a stable solution of standard FCM when
    m >= 1 / (1 - 2 * lambda_max(C_X)) (for lambda_max(C_X) < 1/2); this exact
    form is computed by fuzzifier_upper_bound_yu(). fuzzifier_upper_bound(),
    which the analysis scripts used to set the m grids, normalises the
    deviations jointly instead, C_X ~ Cov(X) / trace(Cov(X)). That is an
    approximation; on this project's data it gives a lower (more conservative)
    bound than the exact form (run_fuzzifier_bound_check.py). In
    high-dimensional data lambda_max is small, so the bound approaches 1; this
    is one face of the high-dimensional problem of FCM described by Winkler,
    Klawonn and Kruse (2011). fuzzifier_upper_bound() computes the bound at
    equal feature weights (missing values replaced by the column mean, i.e. 0
    after standardisation). Weighting and missing values change the geometry,
    so the bound is a guide for choosing the grid of m values; whether a fitted
    model collapsed is checked directly (`collapsed_`).
"""

import time
import warnings

import numpy as np

DISPERSION_EPS = 1e-10
COLLAPSE_TOLERANCE = 1e-3


def fuzzifier_upper_bound_yu(X: np.ndarray, chunk_rows: int = 50_000) -> float:
    """Exact fuzzifier bound of Yu, Cheng and Huang (2004), as stated by Wu (2012).

    lambda_max is the largest eigenvalue of
    C_X = (1/n) sum_i (x_i - xbar)(x_i - xbar)^T / ||x_i - xbar||^2,
    i.e. each deviation from the mean is scaled to unit length before the outer
    products are averaged. Missing values are replaced by the column mean
    (0 for a column with no observed value). Returns inf when lambda_max >= 1/2.
    """
    X = np.asarray(X)
    with warnings.catch_warnings():  # a column with no observed value has no mean; it is set to 0 below
        warnings.simplefilter("ignore", category=RuntimeWarning)
        column_mean = np.nan_to_num(np.nanmean(X, axis=0, dtype=np.float64))
    grand_mean = column_mean  # after mean imputation the grand mean equals the column mean
    outer = np.zeros((X.shape[1], X.shape[1]))
    for start in range(0, len(X), chunk_rows):  # in chunks, to keep memory use low on the full training period
        block = np.asarray(X[start:start + chunk_rows], dtype=np.float64)
        block = np.where(np.isnan(block), column_mean, block) - grand_mean
        norms = np.linalg.norm(block, axis=1)
        unit = block[norms > 0] / norms[norms > 0, None]
        outer += unit.T @ unit
    lambda_max = float(np.linalg.eigvalsh(outer / len(X)).max())
    return np.inf if lambda_max >= 0.5 else 1.0 / (1.0 - 2.0 * lambda_max)


def fuzzifier_upper_bound(X: np.ndarray, weights: np.ndarray | None = None, beta: float = 2.0) -> float:
    """Approximate fuzzifier bound used by the analysis scripts.

    Computed as 1 / (1 - 2 * lambda_max) with lambda_max the largest eigenvalue
    of the trace-normalised covariance matrix of X. This normalises the
    deviations jointly rather than one by one as in Yu, Cheng and Huang (2004);
    see fuzzifier_upper_bound_yu() for the exact form. Kept unchanged so that
    the reported m grids can be reproduced. Missing values are replaced
    by the column mean. If feature weights are given, X is first scaled by
    w_j^(beta/2). Returns inf when lambda_max >= 1/2.
    """
    X = np.asarray(X, dtype=np.float64)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    if weights is not None:
        X = X * np.sqrt(np.asarray(weights, dtype=np.float64) ** beta)
    centred = X - X.mean(axis=0)
    covariance = centred.T @ centred / len(X)
    lambda_max = float(np.linalg.eigvalsh(covariance / np.trace(covariance)).max())
    return np.inf if lambda_max >= 0.5 else 1.0 / (1.0 - 2.0 * lambda_max)


def partition_coefficient(memberships: np.ndarray) -> float:
    """Bezdek's partition coefficient: mean of u_ik^2; 1/c means a completely fuzzy partition."""
    return float((np.asarray(memberships) ** 2).sum(axis=1).mean())


class _Data:
    """Float32 matrices used by the updates: X with zeros at missing entries, X^2 and the mask.

    When nothing is missing the mask is not stored (mask is None).
    """

    def __init__(self, X: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float32)
        missing = np.isnan(X)
        if missing.any():
            self.mask = (~missing).astype(np.float32)
            self.X = np.where(missing, np.float32(0.0), X)
        else:
            self.mask = None
            self.X = X
        self.X2 = self.X * self.X
        self.n, self.p = self.X.shape

    def observed_share(self) -> np.ndarray:
        if self.mask is None:
            return np.ones(self.p)
        return self.mask.mean(axis=0, dtype=np.float64)

    def weighted_sums(self, um: np.ndarray, matrix: str) -> np.ndarray:
        """sum_i u_ik^m A_ij as a (c, p) float64 array for A in {X, X2, mask}."""
        A = {"X": self.X, "X2": self.X2, "mask": self.mask}[matrix]
        if A is None:                                           # fully observed: mask of ones
            return np.repeat(um.sum(axis=0)[:, None], self.p, axis=1)
        return (um.astype(np.float32).T @ A).astype(np.float64)


class WeightedFCM:
    """Feature-weighted fuzzy c-means (single weight vector, partial distances)."""

    def __init__(
        self,
        n_clusters: int = 3,
        m: float = 2.0,
        beta: float = 2.0,
        max_iter: int = 300,
        tol: float = 1e-6,
        random_state: int | None = None,
        dispersion_offset: str | float = "mean",
    ) -> None:
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2.")
        if m <= 1:
            raise ValueError("The fuzzifier m must be greater than 1.")
        if beta <= 1:
            raise ValueError("The weight exponent beta must be greater than 1.")
        if not (dispersion_offset == "mean" or (isinstance(dispersion_offset, (int, float)) and dispersion_offset >= 0)):
            raise ValueError('dispersion_offset must be "mean" or a non-negative number.')
        self.n_clusters = n_clusters
        self.m = m
        self.beta = beta
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.dispersion_offset = dispersion_offset

    # ------------------------------------------------------------------
    # Core computations
    # ------------------------------------------------------------------
    @staticmethod
    def _distances(data: _Data, centers: np.ndarray, column_scale: np.ndarray) -> np.ndarray:
        """d_ik = sum_j s_j M_ij (x_ij - v_kj)^2 with s_j = w_j^beta / rho_j, shape (n, c).

        Expanded into three matrix products so that no n x c x p array is
        needed: sum_j s_j M x^2 - 2 sum_j s_j M x v + sum_j s_j M v^2.
        """
        scale32 = column_scale.astype(np.float32)
        x_term = (data.X2 @ scale32).astype(np.float64)
        cross = (data.X @ (centers * column_scale).T.astype(np.float32)).astype(np.float64)
        v_scaled = (centers * centers * column_scale)
        if data.mask is None:
            v_term = np.broadcast_to(v_scaled.sum(axis=1), (data.n, len(centers)))
        else:
            v_term = (data.mask @ v_scaled.T.astype(np.float32)).astype(np.float64)
        return np.maximum(x_term[:, None] - 2.0 * cross + v_term, 0.0)   # clip rounding noise

    def _memberships(self, distances: np.ndarray) -> np.ndarray:
        """Membership update; a transaction lying exactly on a centre belongs to it fully."""
        exponent = 1.0 / (self.m - 1.0)
        zero = distances <= 0.0
        with np.errstate(divide="ignore"):
            inv = np.where(zero, 0.0, distances ** (-exponent))
        memberships = inv / inv.sum(axis=1, keepdims=True)
        rows_on_centre = zero.any(axis=1)
        if rows_on_centre.any():
            hits = zero[rows_on_centre].astype(float)
            memberships[rows_on_centre] = hits / hits.sum(axis=1, keepdims=True)
        return memberships

    @staticmethod
    def _centers(data: _Data, um: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """v_kj = sum_i u^m M x / sum_i u^m M; an entry without observed mass keeps its previous value."""
        numerator = data.weighted_sums(um, "X")
        denominator = data.weighted_sums(um, "mask")
        centers = previous.copy()
        ok = denominator > 1e-12
        centers[ok] = numerator[ok] / denominator[ok]
        return centers

    @staticmethod
    def _dispersion(data: _Data, um: np.ndarray, centers: np.ndarray, observed_share: np.ndarray) -> np.ndarray:
        """D_j = (1/rho_j) sum_k sum_i u^m M (x - v)^2, shape (p,)."""
        s2 = data.weighted_sums(um, "X2")
        s1 = data.weighted_sums(um, "X")
        s0 = data.weighted_sums(um, "mask")
        per_cluster = s2 - 2.0 * centers * s1 + centers ** 2 * s0
        return np.maximum(per_cluster.sum(axis=0), 0.0) / observed_share

    def _weights(self, dispersion: np.ndarray) -> np.ndarray:
        """w_j = 1 / sum_t ((D_j + a) / (D_t + a))^(1/(beta-1)), computed stably in log space."""
        offset = dispersion.mean() if self.dispersion_offset == "mean" else float(self.dispersion_offset)
        scores = -np.log(dispersion + offset + DISPERSION_EPS) / (self.beta - 1.0)
        scores -= scores.max()
        weights = np.exp(scores)
        return weights / weights.sum()

    def _column_scale(self, weights: np.ndarray) -> np.ndarray:
        # Models saved before partial distances were added have no observed shares (all 1).
        observed_share = getattr(self, "observed_share_", None)
        return weights ** self.beta if observed_share is None else weights ** self.beta / observed_share

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "WeightedFCM":
        """Fit on the training matrix X (n x p); missing values may be NaN."""
        data = _Data(X)
        if data.mask is not None and (data.mask.sum(axis=1) == 0).any():
            raise ValueError("Some rows have no observed value.")
        self.observed_share_ = data.observed_share()
        if (self.observed_share_ == 0).any():
            raise ValueError("Some columns are never observed.")
        rng = np.random.default_rng(self.random_state)
        start = time.perf_counter()

        # Initialisation: c distinct transactions as centres (missing entries set
        # to 0, the training mean after standardisation) and equal weights.
        centers = data.X[rng.choice(data.n, size=self.n_clusters, replace=False)].astype(np.float64)
        weights = np.full(data.p, 1.0 / data.p)
        memberships = self._memberships(self._distances(data, centers, self._column_scale(weights)))

        history = []
        for iteration in range(1, self.max_iter + 1):
            um = memberships ** self.m
            centers = self._centers(data, um, centers)
            weights = self._weights(self._dispersion(data, um, centers, self.observed_share_))
            distances = self._distances(data, centers, self._column_scale(weights))
            new_memberships = self._memberships(distances)
            history.append(float(((new_memberships ** self.m) * distances).sum()))
            change = np.abs(new_memberships - memberships).max()
            memberships = new_memberships
            if change < self.tol:
                break

        self.cluster_centers_ = centers
        self.weights_ = weights
        self.memberships_ = memberships
        self.objective_history_ = np.array(history)
        self.n_iter_ = iteration
        self.converged_ = change < self.tol
        self.fit_seconds_ = time.perf_counter() - start
        self.partition_coefficient_ = partition_coefficient(memberships)
        self.cluster_sizes_ = np.bincount(memberships.argmax(axis=1), minlength=self.n_clusters)
        # Collapse onto the grand mean shows up as a completely fuzzy partition.
        self.collapsed_ = self.partition_coefficient_ - 1.0 / self.n_clusters < COLLAPSE_TOLERANCE
        return self

    def predict_memberships(self, X: np.ndarray) -> np.ndarray:
        """Memberships of new transactions with the fitted centres, weights and shares held fixed."""
        return self._memberships(self._distances(_Data(X), self.cluster_centers_, self._column_scale(self.weights_)))

    def xie_beni(self, X: np.ndarray, memberships: np.ndarray | None = None) -> float:
        """Xie-Beni index (Xie and Beni, 1991) in the weighted space; lower is better.

        XB = sum_i sum_k u_ik^m d_ik / (n * min_{k != l} ||v_k - v_l||^2_s),
        with the same weighted (partial) squared distance used by the algorithm.
        Values are comparable between runs with the same beta only, because
        beta changes the distance itself (de Amorim and Mirkin, 2012).
        """
        data = _Data(X)
        scale = self._column_scale(self.weights_)
        memberships = self.predict_memberships(X) if memberships is None else memberships
        compactness = float(((memberships ** self.m) * self._distances(data, self.cluster_centers_, scale)).sum())
        centers = self.cluster_centers_
        center_distances = ((centers[:, None, :] - centers[None, :, :]) ** 2 * scale).sum(axis=2)
        np.fill_diagonal(center_distances, np.inf)
        separation = float(center_distances.min())
        # Coinciding centres (e.g. after a collapse) mean no separation at all.
        return np.inf if separation <= 0.0 else compactness / (data.n * separation)
