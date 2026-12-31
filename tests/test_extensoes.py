import numpy as np
import pandas as pd

from extensoes import _binary_metrics, fit_firth_logit, prewhitened_ccf


def test_firth_lida_com_separacao():
    x = np.linspace(-2, 2, 80)
    y = (x > 0).astype(float)
    X = np.column_stack([np.ones(len(x)), x])
    fitted = fit_firth_logit(X, y)
    assert np.all(np.isfinite(fitted["beta"]))
    assert fitted["beta"][1] > 0


def test_ccf_detecta_defasagem():
    rng = np.random.default_rng(7)
    x = rng.normal(size=600)
    y = rng.normal(scale=0.4, size=600)
    y[6:] += x[:-6]
    result = prewhitened_ccf(x, y, max_lag=12, max_ar=4)
    assert result["pico_absoluto"]["lag_meses"] == 6


def test_metricas_binarias():
    result = _binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert result["auc"] == 1.0
    assert result["brier"] < result["brier_taxa_base"]
