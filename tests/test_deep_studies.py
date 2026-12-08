import numpy as np
import pytest

from fedmml_triage.config import CLASSES
from fedmml_triage.studies.specialist_45 import ScaledBinaryXGB, combine_base_and_specialist


def test_combine_base_and_specialist_preserves_esi_1_to_3_and_sums_to_one():
    base = np.array([
        [0.80, 0.10, 0.05, 0.03, 0.02],
        [0.01, 0.02, 0.07, 0.70, 0.20],
    ])
    spec = np.array([
        [0.60, 0.40],
        [0.25, 0.75],
    ])
    out = combine_base_and_specialist(base, spec)
    assert out.shape == (2, 5)
    np.testing.assert_allclose(out[:, :3], base[:, :3])
    np.testing.assert_allclose(out[:, 3] + out[:, 4], base[:, 3] + base[:, 4])
    np.testing.assert_allclose(out[1, 3:], [0.90 * 0.25, 0.90 * 0.75])
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


def test_scaled_binary_xgb_produces_valid_probabilities():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 5))
    y = np.array([0] * 45 + [1] * 15)
    clf = ScaledBinaryXGB(n_estimators=5, max_depth=2, n_jobs=1).fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (60, 2)
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(clf.predict(X)) <= {0, 1}


def test_combine_rejects_bad_shapes():
    with pytest.raises(ValueError):
        combine_base_and_specialist(np.ones((3, 5)), np.ones((3, 3)))
