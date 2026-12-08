"""Cross-version joblib deserialization compatibility for frozen scikit-learn 1.6.1 pipelines.

Restores internal helper attributes removed or renamed in newer scikit-learn
releases (1.7+/1.8+/1.9+) without altering model weights or SHA-256 digests.
"""

from pathlib import Path
import joblib
import numpy as np


def _ensure_sklearn_compat():
    """Patch removed internal ColumnTransformer helper class if running on sklearn >= 1.7."""
    import sklearn.compose._column_transformer as ct_mod

    if not hasattr(ct_mod, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        ct_mod._RemainderColsList = _RemainderColsList


def _patch_loaded_estimators(obj, visited=None):
    """Recursively restore SimpleImputer._fill_dtype when unpickled on newer sklearn."""
    if visited is None:
        visited = set()
    oid = id(obj)
    if oid in visited:
        return obj
    visited.add(oid)

    from sklearn.impute import SimpleImputer

    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
            stats = obj.statistics_
            obj._fill_dtype = stats.dtype if hasattr(stats, "dtype") else np.dtype("float64")
        return obj

    if isinstance(obj, (list, tuple)):
        for item in obj:
            _patch_loaded_estimators(item, visited)
    elif isinstance(obj, dict):
        for val in obj.values():
            _patch_loaded_estimators(val, visited)
    elif hasattr(obj, "__dict__"):
        for val in vars(obj).values():
            _patch_loaded_estimators(val, visited)
    return obj


def load_joblib_compat(path):
    """Load a frozen joblib artifact safely across scikit-learn 1.6.x - 1.9.x."""
    _ensure_sklearn_compat()
    model = joblib.load(Path(path))
    return _patch_loaded_estimators(model)
