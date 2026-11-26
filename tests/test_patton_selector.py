"""Cross-check the public selectors against Andrew Patton's MATLAB reference."""

from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import loadmat, savemat
from scipy.signal import lfilter

from bootstrap import select_block_length


@pytest.mark.parametrize("n", [64, 257, 1024, 4096])
def test_block_lengths_against_patton(n, tmp_path):
    octave = shutil.which("octave-cli") or shutil.which("octave")
    if octave is None:
        pytest.skip("Octave is required to run Patton's MATLAB selector")

    rng = np.random.default_rng(1729)
    records = np.column_stack([
        lfilter([1], [1, -phi], rng.normal(size=n))
        for phi in (0, 0.4, 0.85, -0.6)
        for _ in range(10)
    ] + [np.arange(n)])
    savemat(tmp_path / "inputs.mat", {"records": records})
    fixture = Path(__file__).resolve().parent / "fixtures" / "patton"
    subprocess.run(
        [octave, "--no-init-file", "--quiet", "--path", str(fixture), "--eval",
         "load inputs.mat; lengths = opt_block_length_REV_dec07(records); "
         "save('-mat', 'outputs.mat', 'lengths');"],
        cwd=tmp_path, check=True, timeout=120,
    )
    reference = loadmat(tmp_path / "outputs.mat")["lengths"]
    assert reference.shape == (2, records.shape[1])
    for method, lengths in zip(("stationary", "circular"), reference, strict=True):
        # The Python API enforces the minimum feasible block length.
        expected = np.maximum(1, lengths)
        continuous = [select_block_length(x, method=method, round_up=False) for x in records.T]
        np.testing.assert_allclose(continuous, expected, rtol=1e-11, atol=0)
        defaults = [select_block_length(x, method=method) for x in records.T]
        if method == "circular":
            np.testing.assert_array_equal(defaults, np.ceil(expected))
        else:
            np.testing.assert_allclose(defaults, expected, rtol=1e-11, atol=0)
