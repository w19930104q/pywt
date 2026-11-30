"""
Verify periodization-mode decomposition/reconstruction for non-power-of-2
signal lengths (e.g., 257 samples, db4, level=4).  Compares coefficient
lengths and reconstruction quality against the symmetric boundary mode.

When ``original_data_len`` is passed to ``waverec`` with periodization mode,
the reconstruction is trimmed to the original signal length, removing the
single-sample padding duplicate that arises from promoting odd-length
signals to an even period.
"""

import numpy as np
import pytest

import pywt


@pytest.mark.parametrize("mode", ["periodization", "symmetric"])
def test_odd_length_reconstruction(mode):
    """Check coefficient lengths and perfect reconstruction for len=257."""
    signal_len = 257
    wavelet = "db4"
    level = 4

    rng = np.random.default_rng(42)
    x = rng.random(signal_len)

    coeffs = pywt.wavedec(x, wavelet, mode=mode, level=level)

    if mode == "periodization":
        rec = pywt.waverec(coeffs, wavelet, mode=mode,
                           original_data_len=signal_len)
    else:
        rec = pywt.waverec(coeffs, wavelet, mode=mode)

    if mode == "periodization":
        assert len(rec) == signal_len, (
            f"periodization reconstruction length {len(rec)} != {signal_len}")
        assert np.allclose(x, rec), "periodization reconstruction mismatch"
    else:
        assert np.allclose(x, rec[:signal_len]), (
            "symmetric reconstruction mismatch")

    if mode == "periodization":
        rec_full = pywt.waverec(coeffs, wavelet, mode=mode)
        assert len(rec_full) == signal_len + 1
        assert np.allclose(x, rec_full[:signal_len])


def _fmt8(arr):
    """Format up to 8 values compactly."""
    return ", ".join(f"{v:.4f}" for v in arr[:8])


def _verify_and_report():
    """Produce the two-column comparison table for manual inspection."""
    signal_len = 257
    wavelet = "db4"
    level = 4

    rng = np.random.default_rng(42)
    x = rng.random(signal_len)

    results = {}
    for mode in ("periodization", "symmetric"):
        coeffs = pywt.wavedec(x, wavelet, mode=mode, level=level)
        if mode == "periodization":
            rec = pywt.waverec(coeffs, wavelet, mode=mode,
                               original_data_len=signal_len)
        else:
            rec = pywt.waverec(coeffs, wavelet, mode=mode)
        results[mode] = {"coeffs": coeffs, "rec": rec}

    header = f"{'':>40}  {'periodization':>30}  {'symmetric':>30}"
    sep = "-" * 104
    print(header)
    print(sep)

    print(f"{'original length':>40}  {signal_len:>30}  {signal_len:>30}")
    print(f"{'reconstructed length':>40}  {len(results['periodization']['rec']):>30}  {len(results['symmetric']['rec']):>30}")
    print(sep)

    for i in range(level + 1):
        label = f"cA{level}" if i == 0 else f"cD{level - i + 1}"
        lp = len(results["periodization"]["coeffs"][i])
        ls = len(results["symmetric"]["coeffs"][i])
        print(f"  {label:>10} length       {lp:>30}  {ls:>30}")

    print(sep)

    for mode in ("periodization", "symmetric"):
        rec = results[mode]["rec"]
        print(f"{mode} rec first 8: [{_fmt8(rec[:8])}]")
        print(f"{mode} rec last  8: [{_fmt8(rec[-8:])}]")

    print()

    for mode in ("periodization", "symmetric"):
        rec = results[mode]["rec"]
        ok = np.allclose(x, rec[:signal_len])
        print(f"{mode} perfect reconstruction: {ok}")


if __name__ == "__main__":
    _verify_and_report()
