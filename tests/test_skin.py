"""The skin fit must recover known parameters from noisy, made-up readings."""
import numpy as np
import pytest

from first_contact.skin import G, fit, load


def fake(k, k2, seed, noise_mm=0.3):
    rng = np.random.default_rng(seed)
    f = np.tile(np.arange(0, 1100, 100), 6) * G
    x = 2 * f / (k + np.sqrt(k * k + 4 * k2 * f))
    return np.maximum(x + noise_mm * 1e-3 * rng.normal(size=len(f)), 0), f, np.repeat(list("abcdef"), 11)


def test_recovers_known_skin():
    r = fit(*fake(600, 80000, 1))
    assert r["k"] == pytest.approx(600, rel=0.25) and r["stiffness_at_deepest"] == pytest.approx(1900, rel=0.15)
    assert r["straight_line_rms_error_mm"] > 1.3 * r["rms_error_mm"]


def test_linear_skin_is_not_called_stiffening():
    r = fit(*fake(1500, 0, 2))
    assert r["stiffness_at_deepest"] < 1.35 * 1500


def test_rejects_wrong_units(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("depth_mm,scale_g,session\n" + "\n".join(f"{i},{i * 9000},1" for i in range(8)))
    with pytest.raises(ValueError):
        load(p)
