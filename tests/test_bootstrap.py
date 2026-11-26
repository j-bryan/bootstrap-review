from itertools import product
from math import prod
from statistics import variance

import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st
from scipy.stats import chi2
from statsmodels.tsa.arima_process import ArmaProcess

from bootstrap import (
    MeanUncertaintyResult,
    acf_truncation,
    acorr,
    block_bootstrap,
    iid_mean,
    nonoverlapping_batch_means,
    select_block_length,
)


BLOCK_METHODS = ("circular", "stationary", "tapered")


@pytest.mark.parametrize("method", BLOCK_METHODS)
def test_length_one_is_empirical_iid_bootstrap(method):
    # A uniform draw from [0, 1, 2, 3] has variance 5/4.
    fit = block_bootstrap([0, 1, 2, 3], method=method, block_length=1)
    assert isinstance(fit, MeanUncertaintyResult)
    assert fit.mean == 1.5
    assert fit.n_observations == 4
    assert fit.block_length == 1
    assert fit.long_run_variance == pytest.approx(5 / 4)
    assert fit.variance_of_mean == pytest.approx(5 / 16)
    assert fit.standard_error == pytest.approx(np.sqrt(5) / 4)


def test_circular_variance_matches_exhaustive_resampling():
    x = np.array([0, 1, 2, 3])
    blocks = [(0, 1), (1, 2), (2, 3), (3, 0)]
    means = [x[list(a + b)].mean() for a, b in product(blocks, repeat=2)]
    fit = block_bootstrap(x + 10**9, method="circular", block_length=2)
    assert fit.variance_of_mean == pytest.approx(np.var(means))
    assert block_bootstrap(x, method="circular", block_length=4).long_run_variance == 0


@pytest.mark.parametrize("block_length", [2, 2.5])
def test_stationary_variance_matches_exhaustive_resampling(block_length):
    x = np.array([0, 1, 2, 3])
    n = x.size
    restart = 1 / block_length
    variance_of_mean = 0.0
    for indices in product(range(n), repeat=n):
        probability = (
            prod(
                restart / n + (1 - restart) * (j == (i + 1) % n)
                for i, j in zip(indices, indices[1:])
            )
            / n
        )
        variance_of_mean += probability * (x[list(indices)].mean() - x.mean()) ** 2
    fit = block_bootstrap(x, method="stationary", block_length=block_length)
    assert fit.block_length == block_length
    assert fit.variance_of_mean == pytest.approx(variance_of_mean)
    if block_length == 2:
        assert fit.long_run_variance == pytest.approx(55 / 64)


def test_tapered_variance_for_two_overlapping_blocks():
    # With b=3 the taper is [a, 1, a]. The two weighted sums differ by 3+6a.
    a = 50 / 129
    expected = (3 + 6 * a) ** 2 / (4 * (1 + 2 * a**2))
    x = [0, 1, 4, 9]
    fit = block_bootstrap(x, method="tapered", block_length=3)
    assert fit.long_run_variance == pytest.approx(expected)
    assert block_bootstrap(x, method="tapered", block_length=4).long_run_variance == 0


def test_acf_is_centered_and_uses_linear_lags():
    # Centered observations [-2, 0, 2] have lag products 8, 0, -4.
    np.testing.assert_allclose(acorr([10, 12, 14]), [1, 0, -0.5], atol=1e-15)


def test_truncation_and_iid_baselines():
    x = [10, 12, 14]
    assert acf_truncation(x, method="zero").max_lag == 1
    assert acf_truncation(x, method="zero").variance_of_mean == pytest.approx(4 / 3)
    assert iid_mean(x).variance_of_mean == pytest.approx(4 / 3)
    # The ACF begins [1, 0, -0.75, 0, 0.5], so the first minimum is at lag two.
    assert acf_truncation([1, 0, -1, 0] * 2, method="minimum").max_lag == 2
    assert acf_truncation([0, 1], method="minimum").max_lag == 1
    # The first negative lag is included, so anticorrelation can reduce the estimate.
    assert acf_truncation(
        [0, 2, 0, 2], method="zero"
    ).variance_of_mean == pytest.approx(0)
    # Batch means are 1, 3, 5. The final sample is outside the complete batches.
    batch = nonoverlapping_batch_means([0, 2, 2, 4, 4, 6, 100], block_length=2)
    assert batch.variance_of_mean == pytest.approx(2 * variance([1, 3, 5]) / 7)
    assert batch.n_observations == 7
    assert batch.block_length == 2


@pytest.mark.parametrize("method", BLOCK_METHODS)
def test_constant_records_have_zero_bootstrap_standard_error(method):
    assert block_bootstrap([2.5] * 20, method=method).standard_error == 0


@pytest.mark.parametrize("method", ("minimum", "zero"))
def test_acf_for_constant_records_uses_lag_zero(method):
    fit = acf_truncation([2.5] * 20, method=method)
    assert fit.standard_error == 0
    assert fit.max_lag == 0


def test_constant_records_have_zero_standard_error_for_iid_and_batch_means():
    x = [2.5] * 20
    assert iid_mean(x).standard_error == 0
    assert nonoverlapping_batch_means(x, block_length=2).standard_error == 0


def test_invalid_inputs_and_short_automatic_fit():
    with pytest.raises(ValueError, match="finite"):
        block_bootstrap([0, np.nan], method="circular")
    with pytest.raises(ValueError, match="one-dimensional"):
        block_bootstrap([[0, 1], [2, 3]], method="stationary")
    with pytest.raises(ValueError, match="integer"):
        block_bootstrap([0, 1, 2], method="tapered", block_length=1.5)
    with pytest.raises(ValueError, match="positive|at least one"):
        block_bootstrap([0, 1, 2], method="stationary", block_length=0)
    with pytest.raises(ValueError, match="block length"):
        nonoverlapping_batch_means([0, 1, 2], block_length=2)
    with pytest.raises(ValueError, match="constant"):
        acorr([2, 2])
    assert block_bootstrap([0, 1], method="circular").block_length == 1


def test_unknown_methods_raise_value_error():
    with pytest.raises(ValueError, match="method"):
        block_bootstrap([0, 1], method="unknown", block_length=1)
    with pytest.raises(ValueError, match="method"):
        select_block_length([0, 1], method="unknown")
    with pytest.raises(ValueError, match="method"):
        acf_truncation([0, 1], method="unknown")


@pytest.mark.parametrize(
    "x", [np.arange(100.0), np.random.default_rng(200).normal(size=100)]
)
def test_automatic_block_lengths_match_direct_pilot(x):
    # Compute the Patton pilot independently using full correlation and
    # covariance matrices. The trend exercises the no-insignificant-run case.
    n = x.size
    max_lag = int(np.ceil(np.sqrt(n))) + 5
    windows = np.lib.stride_tricks.sliding_window_view(x, max_lag + 1)
    correlations = np.corrcoef(windows, rowvar=False)[-1, -2::-1]
    small = np.abs(correlations) < 2 * np.sqrt(np.log10(n) / n)
    m = next(
        (i + 1 for i in range(max_lag - 4) if all(small[i : i + 5])),
        max((i + 1 for i, flag in enumerate(small) if not flag), default=1),
    )
    bandwidth = min(2 * m, max_lag)
    windows = np.lib.stride_tricks.sliding_window_view(x, bandwidth + 1)
    acv = np.cov(windows, rowvar=False)[-1, ::-1]
    lag = np.arange(1, bandwidth + 1)
    weighted = acv[1:] * np.minimum(1, 2 * (1 - lag / bandwidth))
    g = 2 * np.dot(lag, weighted)
    # Published constants are rounded to 5.45 and 1.1.
    g_tapered = -5.45 * 2 * np.dot(lag**2, weighted)
    spectrum_squared = (acv[0] + 2 * sum(weighted)) ** 2
    cap = np.ceil(min(3 * np.sqrt(n), n / 3))

    sb = np.clip((n * g**2 / spectrum_squared) ** (1 / 3), 1, cap)
    cb = np.clip((1.5 * n * g**2 / spectrum_squared) ** (1 / 3), 1, cap)
    tb = np.clip((4 * n * g_tapered**2 / (1.1 * spectrum_squared)) ** (1 / 5), 1, cap)
    assert block_bootstrap(x, method="stationary").block_length == pytest.approx(sb)
    assert block_bootstrap(x, method="circular").block_length == np.ceil(cb)
    assert select_block_length(x, method="tapered", round_up=False) == pytest.approx(
        tb, rel=0.001
    )
    assert block_bootstrap(x, method="tapered").block_length == np.ceil(tb)
    for method in BLOCK_METHODS:
        assert (
            select_block_length(x, method=method)
            == block_bootstrap(x, method=method).block_length
        )


def _arma_records(n, draws, phi, theta, mean, scale, seed):
    rng = np.random.default_rng(seed)
    process = ArmaProcess([1, -phi], [1, theta])
    return mean + process.generate_sample(
        nsample=(draws, n),
        axis=1,
        scale=scale,
        burnin=512,
        distrvs=rng.standard_normal,
    )


@settings(max_examples=32, derandomize=True, deadline=None)
@given(
    n=st.integers(1024, 4096),
    phi=st.floats(-0.7, 0.7),
    theta=st.floats(-0.4, 0.4),
    mean=st.floats(-10, 10),
    scale=st.floats(0.25, 3),
    block_length=st.integers(32, 48),
    seed=st.integers(0, 2**32 - 1),
)
@example(n=1024, phi=0.7, theta=0.4, mean=3, scale=1, block_length=32, seed=7401)
@example(n=1025, phi=-0.7, theta=-0.4, mean=-3, scale=2, block_length=48, seed=7401)
@example(n=2048, phi=0, theta=0, mean=3, scale=1, block_length=32, seed=7401)
@example(n=2048, phi=-0.3, theta=0.1, mean=3, scale=1, block_length=32, seed=7401)
@example(n=2048, phi=0.3, theta=0.2, mean=3, scale=1, block_length=32, seed=7401)
@example(n=2048, phi=0.65, theta=0.15, mean=3, scale=1, block_length=32, seed=7401)
@example(n=4096, phi=0, theta=-0.4, mean=0, scale=1, block_length=48, seed=7401)
def test_block_estimators_on_arma_draws(n, phi, theta, mean, scale, block_length, seed):
    draws = 128
    records = _arma_records(n, draws, phi, theta, mean, scale, seed)

    # For stationary ARMA(1, 1), gamma(k) = phi**(k-1) * gamma(1) for k >= 1.
    gamma0 = scale**2 * (1 + 2 * phi * theta + theta**2) / (1 - phi**2)
    gamma1 = phi * gamma0 + theta * scale**2
    # There are n-k pairs at lag k above the sample covariance matrix diagonal.
    lags = np.arange(1, n)
    target = (n * gamma0 + 2 * gamma1 * np.dot(n - lags, phi ** (lags - 1))) / n**2

    means = records.mean(axis=1)
    assert abs(means.mean() - mean) < 6 * np.sqrt(target / draws)
    # Gaussian records give a chi-square law for the variance across draws.
    lower, upper = chi2.ppf([1e-8, 1 - 1e-8], df=draws - 1) / (draws - 1)
    assert lower < np.var(means, ddof=1) / target < upper

    # The average over independent records has both finite-record/block bias
    # and Monte Carlo error. The bias budget is for the ranges generated here.
    for method in (*BLOCK_METHODS, "batch"):
        fits = [
            (
                nonoverlapping_batch_means(x, block_length=block_length)
                if method == "batch"
                else block_bootstrap(x, method=method, block_length=block_length)
            )
            for x in records
        ]
        np.testing.assert_allclose([fit.mean for fit in fits], means, atol=1e-14)
        estimates = [fit.variance_of_mean for fit in fits]
        tolerance = 0.20 * target + 6 * np.std(estimates, ddof=1) / np.sqrt(draws)
        assert np.mean(estimates) == pytest.approx(target, abs=tolerance), method


@settings(max_examples=50, derandomize=True)
@given(
    n=st.integers(2, 48),
    phi=st.floats(-0.9, 0.9),
    theta=st.floats(-0.8, 0.8),
    seed=st.integers(0, 2**32 - 1),
    data=st.data(),
)
def test_short_arma_records_match_direct_resampling_variances(n, phi, theta, seed, data):
    x = _arma_records(n, 1, phi, theta, mean=3, scale=1, seed=seed)[0]
    block_length = data.draw(st.integers(1, n), label="integer block length")
    stationary_length = data.draw(st.floats(1, 2 * n), label="mean block length")
    starts = np.arange(n)
    offsets = np.arange(block_length)
    circular_sums = x[(starts[:, None] + offsets) % n].sum(axis=1)
    positions = (offsets + 0.5) / block_length
    taper = np.minimum(1, np.minimum(positions, 1 - positions) / 0.43)
    tapered_sums = x[starts[: n - block_length + 1, None] + offsets] @ taper

    # Start uniformly and propagate the conditional expected centered value
    # by one step of the restart-or-advance Markov chain for each lag.
    restart = 1 / stationary_length
    transition = np.full((n, n), restart / n)
    transition[starts, (starts + 1) % n] += 1 - restart
    centered = x - x.mean()
    conditional = centered
    stationary_sum_variance = n * np.mean(centered**2)
    for lag in range(1, n):
        conditional = transition @ conditional
        stationary_sum_variance += 2 * (n - lag) * np.mean(centered * conditional)

    for method, length, target in (
        ("circular", block_length, np.var(circular_sums) / (n * block_length)),
        ("tapered", block_length, np.var(tapered_sums) / (n * (taper @ taper))),
        ("stationary", stationary_length, stationary_sum_variance / n**2),
    ):
        fit = block_bootstrap(x, method=method, block_length=length)
        assert fit.n_observations == n
        assert fit.mean == pytest.approx(x.mean())
        assert fit.block_length == length
        assert fit.variance_of_mean == pytest.approx(target, rel=1e-10, abs=1e-14)
        assert fit.standard_error == pytest.approx(np.sqrt(target), abs=1e-14)
