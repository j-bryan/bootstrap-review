"""Estimate the standard error of a mean from evenly spaced observations."""

from dataclasses import dataclass
from math import sqrt
from operator import index
from typing import Literal, SupportsFloat, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import correlate

type BlockMethod = Literal["circular", "stationary", "tapered"]
type TruncationMethod = Literal["minimum", "zero"]
type FloatArray = NDArray[np.float64]

_TAPER_WIDTH = 0.43

# The pilot uses the absolute lag moment for circular and stationary blocks,
# and the second lag moment for tapered blocks. Section 7 of Tapered Block
# Bootstrap for Unit Root Testing gives the tapered bias constant in terms of
# half the curvature of the normalized taper autocorrelation at zero. The
# tapered variance constant is four times the integral of its square on [0, 1].
_TAPER_HALF_CURVATURE = 1 / (_TAPER_WIDTH * (1 - 4 * _TAPER_WIDTH / 3))
_PLUGIN_CONSTANTS: dict[BlockMethod, tuple[int, float, float]] = {
    "circular": (1, 2, 4 / 3),
    "stationary": (1, 2, 2),
    "tapered": (2, 4 * _TAPER_HALF_CURVATURE**2, 1.099289122),
}


@dataclass(frozen=True)
class MeanUncertaintyResult:
    """The sample mean and its estimated uncertainty.

    Long-run variance is the estimated variance of the mean multiplied by
    the number of observations. The effective block length or largest included
    ACF lag is recorded when applicable.
    """

    mean: float
    n_observations: int
    long_run_variance: float
    block_length: int | float | None = None
    max_lag: int | None = None

    @property
    def variance_of_mean(self) -> float:
        return self.long_run_variance / self.n_observations

    @property
    def standard_error(self) -> float:
        return sqrt(self.variance_of_mean)


def block_bootstrap(
    data: ArrayLike,
    *,
    method: BlockMethod,
    block_length: SupportsFloat | SupportsIndex | None = None,
) -> MeanUncertaintyResult:
    """Compute the analytic block-bootstrap standard error of the sample mean.

    Supply a single one-dimensional record with at least two observations.
    The circular and tapered methods use integer block lengths from one to
    the record size. The stationary method uses a geometric mean block
    length, which may be any finite real number greater than or equal to one.
    With block_length=None, use the automatic flat-top pilot.

    The result uses the variance of the resampling distribution directly,
    without Monte Carlo draws.

    Example
    -------
    >>> result = block_bootstrap([0, 1, 2, 3], method="stationary", block_length=2)
    >>> result.variance_of_mean
    0.21484375
    """
    _validate_block_method(method)
    values = _series(data)
    centered = _center(values)
    if block_length is None:
        block_length = _select_block_length(
            centered, method, round_up=method != "stationary"
        )

    length: int | float
    if method == "stationary":
        length = _mean_block_length(block_length)
        variance = _stationary_variance(centered, length)
    else:
        length = _integer_block_length(block_length, values.size)
        if method == "circular":
            variance = _circular_variance(centered, length)
        else:
            variance = _tapered_variance(centered, length)
    return MeanUncertaintyResult(
        mean=float(values.mean()),
        n_observations=values.size,
        long_run_variance=variance,
        block_length=length,
    )


def select_block_length(
    data: ArrayLike,
    *,
    method: BlockMethod,
    round_up: bool | None = None,
) -> int | float:
    """Estimate the MSE-optimal block length with a flat-top pilot.

    The pilot uses Patton's revised aligned-window procedure and
    method-specific plug-in constants. Short records and degenerate pilots
    return one. By default, round up for circular and tapered blocks and
    return the continuous estimate for stationary blocks. Set round_up=False
    to inspect the continuous estimate for any method.
    """
    _validate_block_method(method)
    if round_up is None:
        round_up = method != "stationary"
    return _select_block_length(_center(_series(data)), method, round_up=round_up)


def acf_truncation(
    data: ArrayLike, *, method: TruncationMethod
) -> MeanUncertaintyResult:
    """Estimate mean uncertainty by summing autocovariances through a cutoff.

    Use the first local minimum (method="minimum") or first nonpositive lag
    (method="zero"). The cutoff is included. If no cutoff is found, use all
    available lags. For constant records, include only lag zero. The lag-zero
    term uses sample variance, and negative sums are clipped to zero.
    """
    values = _series(data)
    covariance = _autocovariance(_center(values))
    if method == "minimum":
        cutoffs = np.flatnonzero(
            (covariance[1:-1] < covariance[:-2]) & (covariance[1:-1] <= covariance[2:])
        )
    elif method == "zero":
        cutoffs = np.flatnonzero(covariance[1:] <= 0)
    else:
        raise ValueError("method must be 'minimum' or 'zero'")

    max_lag = int(cutoffs[0]) + 1 if cutoffs.size else values.size - 1
    if covariance[0] == 0:
        max_lag = 0
    sample_std = np.sqrt(covariance[0] * values.size / (values.size - 1))
    variance = max(0.0, float(sample_std**2 + 2 * np.sum(covariance[1 : max_lag + 1])))
    return MeanUncertaintyResult(
        float(values.mean()), values.size, variance, max_lag=max_lag
    )


def iid_mean(data: ArrayLike) -> MeanUncertaintyResult:
    """Estimate sample-mean variance assuming independent observations."""
    values = _series(data)
    variance = float(np.var(_center(values), ddof=1))
    return MeanUncertaintyResult(float(values.mean()), values.size, variance)


def nonoverlapping_batch_means(
    data: ArrayLike, *, block_length: SupportsIndex
) -> MeanUncertaintyResult:
    """Estimate the uncertainty of the full record's mean using batch means.

    Use at least two complete blocks. Discard any trailing partial block
    when estimating long-run variance and use the full record size to
    compute the variance of the mean.
    """
    values = _series(data)
    n = values.size
    length = _integer_block_length(block_length, n // 2)
    complete = n // length * length
    means = _center(values[:complete]).reshape(-1, length).mean(axis=1)
    variance = length * float(np.var(means, ddof=1))
    return MeanUncertaintyResult(float(values.mean()), n, variance, block_length=length)


def acorr(data: ArrayLike, std: float | None = None) -> FloatArray:
    """Return the centered, linear ACF for lags 0 through N-1.

    By default, normalize by the empirical lag-zero autocovariance. Supply
    std to normalize by an external variance instead. For constant data
    without an external scale, the ACF is undefined.
    """
    covariance = _autocovariance(_center(_series(data)))
    if std is None:
        variance = covariance[0]
    else:
        if not np.isfinite(std) or std <= 0:
            raise ValueError("std must be positive and finite")
        variance = std**2
    if variance <= 0:
        raise ValueError("autocorrelation is undefined for a constant record")
    return covariance / variance


def _series(data: ArrayLike) -> FloatArray:
    """Validate a single real-valued record and convert it to float64."""
    values = np.asarray(data)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("expected a one-dimensional record with at least two samples")
    if np.iscomplexobj(values):
        raise ValueError("record must be real-valued")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("record must contain only finite values")
    return values


def _center(values: FloatArray) -> FloatArray:
    # Shift before computing the mean to preserve small fluctuations around
    # a large offset and return exactly zero for constant records.
    shifted = values - values[0]
    return shifted - shifted.mean()


def _validate_block_method(method: BlockMethod) -> None:
    if method not in _PLUGIN_CONSTANTS:
        raise ValueError("method must be 'circular', 'stationary', or 'tapered'")


def _integer_block_length(value: SupportsFloat | SupportsIndex, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, SupportsIndex):
        raise ValueError("block length must be an integer")
    try:
        length = index(value)
    except TypeError as exc:
        raise ValueError("block length must be an integer") from exc
    if not 1 <= length <= maximum:
        raise ValueError(f"block length must be between 1 and {maximum}")
    return length


def _mean_block_length(value: SupportsFloat | SupportsIndex) -> float:
    message = "expected a finite mean block length of at least one"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    length = float(value)
    if not np.isfinite(length) or length < 1:
        raise ValueError(message)
    return length


def _autocovariance(centered: FloatArray) -> FloatArray:
    """Linear autocovariances at lags 0 through N-1, divided by N."""
    n = centered.size
    result = correlate(centered, centered, mode="full", method="auto")[n - 1 :] / n
    result[0] = np.dot(centered, centered) / n
    return result


def _circular_variance(centered: FloatArray, block_length: int) -> float:
    if block_length == centered.size:
        return 0.0
    wrapped = np.concatenate((centered, centered[: block_length - 1]))
    sums = correlate(wrapped, np.ones(block_length), mode="valid", method="auto")
    return float(np.var(sums)) / block_length


def _stationary_variance(centered: FloatArray, block_length: float) -> float:
    covariance = _autocovariance(centered)
    n = centered.size
    lags = np.arange(1, n)
    q = 1 - 1 / block_length
    fraction = lags / n
    weights = (1 - fraction) * q**lags + fraction * q ** (n - lags)
    return max(0.0, float(covariance[0] + 2 * np.dot(weights, covariance[1:])))


def _tapered_variance(centered: FloatArray, block_length: int) -> float:
    positions = (np.arange(block_length) + 0.5) / block_length
    weights = np.minimum(1, np.minimum(positions, 1 - positions) / _TAPER_WIDTH)
    scores = correlate(centered, weights, mode="valid", method="auto")
    return float(np.var(scores) / np.dot(weights, weights))


def _select_block_length(
    centered: FloatArray, method: BlockMethod, *, round_up: bool
) -> int | float:
    n = centered.size
    run_length = max(5, int(np.sqrt(np.log10(n))))
    max_lag = int(np.ceil(np.sqrt(n))) + run_length
    fallback = 1 if round_up else 1.0
    if n - max_lag < 2 or not np.any(centered):
        return fallback

    _, correlations = _aligned_lags(centered, max_lag)
    if correlations[0] == 0:
        return fallback
    threshold = 2 * np.sqrt(np.log10(n) / n)
    small = np.abs(correlations[1:]) < threshold
    runs = np.lib.stride_tricks.sliding_window_view(small, run_length)
    first_run = np.flatnonzero(runs.all(axis=1))
    if first_run.size:
        m = int(first_run[0]) + 1
    else:
        m = int(np.flatnonzero(~small)[-1]) + 1
    bandwidth = min(2 * m, max_lag)

    covariances, _ = _aligned_lags(centered, bandwidth)
    lags = np.arange(-bandwidth, bandwidth + 1)
    symmetric = np.concatenate((covariances[:0:-1], covariances))
    weights = np.clip(2 * (1 - np.abs(lags / bandwidth)), 0, 1)
    weighted = weights * symmetric
    lag_power, bias_factor, variance_factor = _PLUGIN_CONSTANTS[method]
    order = 2 * lag_power + 1
    spectral_sum = abs(np.sum(weighted))
    moment = abs(np.dot(np.abs(lags) ** lag_power, weighted))
    if moment == 0:
        return fallback

    cap = np.ceil(min(3 * np.sqrt(n), n / 3))
    if spectral_sum == 0:
        length = cap
    else:
        ratio = moment / spectral_sum
        estimate = (n * bias_factor / variance_factor) ** (1 / order) * ratio ** (
            2 / order
        )
        length = np.clip(estimate, 1, cap)
    return int(np.ceil(length)) if round_up else float(length)


def _aligned_lags(centered: FloatArray, max_lag: int) -> tuple[FloatArray, FloatArray]:
    """First column of the pilot's covariance and correlation matrices.

    Each lag uses the same response suffix, with both paired slices centered
    within the common window.
    """
    response = _center(centered[max_lag:])
    response_norm = np.linalg.norm(response)
    size = response.size
    covariances = np.empty(max_lag + 1)
    correlations = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        start = max_lag - lag
        predictor = _center(centered[start : start + size])
        cross_product = np.dot(response, predictor)
        covariances[lag] = cross_product / (size - 1)
        norm = response_norm * np.linalg.norm(predictor)
        if norm > 0:
            correlations[lag] = cross_product / norm
    return covariances, correlations
