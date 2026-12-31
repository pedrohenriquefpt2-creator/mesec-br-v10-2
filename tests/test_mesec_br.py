import numpy as np
import pandas as pd

from mesec_br import (
    add_gap_columns,
    ensemble_mixture,
    evaluate_threshold,
    fit_ar1,
    hp_trend,
)


def test_gap_principal_eh_em_pontos_percentuais():
    df = pd.DataFrame({
        "data": pd.date_range("2020-01-01", periods=80, freq="MS"),
        "credito_pib": np.linspace(40, 55, 80),
    })
    out = add_gap_columns(df, "credito_pib", 129600, 60, "x")
    esperado = out["credito_pib"] - out["x_tendencia_1s"]
    assert np.allclose(out["x_gap_pp_1s"].dropna(), esperado.dropna())
    assert out["x_gap_pp_1s"].iloc[:59].isna().all()


def test_hp_tendencia_constante():
    y = np.full(50, 42.0)
    assert np.allclose(hp_trend(y, 129600), y)


def test_metricas_usam_mesma_unidade():
    dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    gap = np.zeros(48)
    gap[12:24] = 3.0  # janela de 12 meses antes de jan/2020
    result = evaluate_threshold(
        dates, gap, 2.0,
        {"teste": ("2020-01-01", "2020-03-01")},
        window_periods=12, freq="M",
    )
    assert result["tp"] == 12
    assert result["fp"] == 0
    assert result["sensibilidade_periodo"] == 1.0
    assert result["especificidade_periodo"] == 1.0
    assert result["youden_periodo"] == 1.0
    assert result["recall_eventos_janelas_completas"] == 1.0


def test_ar1_preserva_intercepto():
    rng = np.random.default_rng(1)
    y = np.zeros(1000)
    for t in range(1, len(y)):
        y[t] = 0.4 + 0.8 * y[t - 1] + rng.normal(0, 0.1)
    intercept, phi, _ = fit_ar1(y)
    assert abs(intercept - 0.4) < 0.08
    assert abs(phi - 0.8) < 0.05


def test_ensemble_mistura_trajetorias():
    levels = {
        "a": np.zeros((100, 2)),
        "b": np.full((100, 2), 10.0),
    }
    gaps = np.zeros((100, 2))
    result = ensemble_mixture(levels, gaps)
    assert result["nivel_final_media"] == 5.0
    assert result["nivel_final_p05"] == 0.0
    assert result["nivel_final_p95"] == 10.0
