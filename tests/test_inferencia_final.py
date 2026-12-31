import numpy as np
import pandas as pd

from inferencia_final import (
    auc_score,
    average_precision,
    clopper_pearson,
    diebold_mariano,
    expanding_quantile_alerts,
    moving_block_bootstrap_alert,
    simplex_weights,
    sup_mean_shift,
    weighted_quantile,
)


def test_diebold_mariano_identico_e_pior():
    rng = np.random.default_rng(1)
    bench = rng.normal(0, 1, 120)
    same = diebold_mariano(bench, bench, horizonte=6)
    assert same["diferencial_medio_perda_quadratica_modelo_menos_ingenuo"] == 0
    worse = diebold_mariano(bench + 0.5, bench, horizonte=6)
    assert worse["diferencial_medio_perda_quadratica_modelo_menos_ingenuo"] > 0
    assert worse["estatistica_dm_hln"] > 0
    assert 0 <= worse["p_bilateral_hln"] <= 1


def test_clopper_pearson_quatro_eventos_e_largo():
    lo, hi = clopper_pearson(1, 4)
    assert lo < 0.25 < hi
    assert hi - lo > 0.7  # quatro eventos não sustentam precisão fina
    lo3, hi3 = clopper_pearson(3, 4)
    assert lo3 < 0.75 < hi3


def test_block_bootstrap_deterministico_e_intervalos_validos():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0] * 6, dtype=bool)
    alert = np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1] * 6, dtype=bool)
    a = moving_block_bootstrap_alert(y, alert, block_length=6, n_boot=500, seed=3)
    b = moving_block_bootstrap_alert(y, alert, block_length=6, n_boot=500, seed=3)
    assert a == b
    for vals in a["metricas"].values():
        assert vals["ic95_percentil_inf"] <= vals["ic95_percentil_sup"]
        assert vals["fracao_replicas_validas"] > 0.9


def test_weighted_quantile_e_simplex():
    values = [0.0, 10.0, 20.0]
    assert weighted_quantile(values, [1, 0, 0], 0.5) == 0.0
    assert weighted_quantile(values, [0, 0, 1], 0.5) == 20.0
    weights = simplex_weights(3, 0.25)
    assert len(weights) == 15
    assert all(abs(sum(w) - 1) < 1e-12 for w in weights)


def test_auc_e_precisao_media():
    y = np.array([0, 0, 1, 1], dtype=bool)
    assert auc_score(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc_score(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert average_precision(y, [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_quantil_expansivo_sem_vazamento():
    score = np.arange(60, dtype=float)
    alerts, available = expanding_quantile_alerts(score, min_history=20)
    altered = score.copy(); altered[40:] += 1000
    alerts2, available2 = expanding_quantile_alerts(altered, min_history=20)
    assert np.array_equal(alerts[:40], alerts2[:40])
    assert np.array_equal(available[:40], available2[:40])
    assert not available[:20].any()


def test_sup_mudanca_media_detecta_quebra_sintetica():
    rng = np.random.default_rng(4)
    y = np.concatenate([rng.normal(0, 0.3, 80), rng.normal(2, 0.3, 80)])
    dates = pd.date_range("2000-01-01", periods=160, freq="MS")
    result = sup_mean_shift(y, dates, trim=24, block_length=6,
                            n_boot=199, seed=5)
    assert abs(result["indice_quebra"] - 80) <= 3
    assert result["diferenca_medias_depois_menos_antes"] > 1.5
    assert result["p_block_bootstrap"] < 0.05
