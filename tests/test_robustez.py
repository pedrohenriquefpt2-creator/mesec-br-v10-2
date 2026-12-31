import numpy as np
import pandas as pd

from mesec_br import Config
from robustez import (
    _mask_burn_in,
    custo_perda_grade,
    escolher_limiar_custo,
    previsoes_oos,
    revisoes_spec,
)


def test_burn_in_apenas_mascara_inicio():
    gap = np.arange(10, dtype=float)
    masked = _mask_burn_in(gap, 4)
    assert np.isnan(masked[:3]).all()
    assert np.array_equal(masked[3:], gap[3:])


def test_custo_perda_escolhe_menor_custo_e_empate_maior_limiar():
    grid = pd.DataFrame({
        "limiar_pp": [0.0, 1.0, 2.0, 3.0],
        "fn": [0, 2, 4, 10],
        "fp": [10, 6, 2, 0],
        "n_periodos_avaliacao": [100, 100, 100, 100],
    })
    grade = custo_perda_grade(grid, razoes=(1.0,))
    # Custos 1:1 = 10, 8, 6, 10 -> limiar 2.
    choice = escolher_limiar_custo(grade, 1.0)
    assert choice["limiar_escolhido_pp"] == 2.0
    assert choice["custo_minimo"] == 6.0
    # Empate artificial: maior limiar vence (menos alertas).
    grid2 = grid.copy()
    grid2.loc[3, "fn"] = 6  # custo 6, empata com limiar 2
    choice2 = escolher_limiar_custo(custo_perda_grade(grid2, razoes=(1.0,)), 1.0)
    assert choice2["limiar_escolhido_pp"] == 3.0


def test_revisoes_detecta_mudanca_sinal_e_limiar():
    dates = pd.date_range("2020-01-01", periods=6, freq="MS")
    gap_1s = np.array([-1.0, 0.5, 2.5, 3.0, 1.0, -0.5])
    gap_2s = np.array([0.5, 0.6, 1.5, 3.5, 1.2, -0.4])
    summary, episodes = revisoes_spec(dates, gap_1s, gap_2s, limiar_pp=2.0)
    assert summary["periodos_mudanca_sinal"] == 1
    assert summary["periodos_mudanca_classificacao_limiar"] == 1
    assert summary["erro_medio_absoluto_pp"] > 0
    tipos = {e["tipo"] for e in episodes}
    assert tipos == {"mudanca_de_sinal", "mudanca_de_classificacao_limiar"}


def _monthly_sintetico(n=320, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=n, freq="MS")
    level = 35 + np.cumsum(rng.normal(0.05, 0.25, n))
    return pd.DataFrame({"data": dates, "credito_pib": level})


def test_previsao_oos_sem_vazamento_do_futuro():
    """Alterar o futuro não muda previsões de origens anteriores."""
    monthly = _monthly_sintetico()
    cfg = Config()
    base = previsoes_oos(monthly, cfg, horizontes=(6,),
                         origem_minima="2015-01-01")
    alterado = monthly.copy()
    corte = pd.Timestamp("2020-01-01")
    alterado.loc[alterado["data"] >= corte, "credito_pib"] += 20.0
    novo = previsoes_oos(alterado, cfg, horizontes=(6,),
                         origem_minima="2015-01-01")
    cols = ["origem", "nivel_ar1_tendencia", "gap_ar1_tendencia_pp",
            "nivel_tendencia_ancorada", "ar1_phi_origem"]
    antes_base = base[pd.to_datetime(base["origem"]) < corte][cols].reset_index(drop=True)
    antes_novo = novo[pd.to_datetime(novo["origem"]) < corte][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(antes_base, antes_novo)


def test_previsao_oos_intervalos_ordenados():
    monthly = _monthly_sintetico()
    prev = previsoes_oos(monthly, Config(), horizontes=(6, 12),
                         origem_minima="2015-01-01")
    assert not prev.empty
    assert (prev["ar1_intervalo95_inf"] <= prev["ar1_intervalo80_inf"]).all()
    assert (prev["ar1_intervalo80_sup"] <= prev["ar1_intervalo95_sup"]).all()
    assert (prev["ar1_intervalo80_inf"] <= prev["nivel_ar1_tendencia"]).all()
    assert (prev["nivel_ar1_tendencia"] <= prev["ar1_intervalo80_sup"]).all()


def test_tendencia_simples_recupera_reta():
    dates = pd.date_range("2000-01-01", periods=320, freq="MS")
    monthly = pd.DataFrame({
        "data": dates,
        "credito_pib": 30.0 + 0.1 * np.arange(320),  # +1,2 p.p./ano
    })
    prev = previsoes_oos(monthly, Config(), horizontes=(12,),
                         origem_minima="2015-01-01")
    erro = (prev["nivel_realizado"] - prev["nivel_tendencia_ancorada"]).abs()
    assert erro.max() < 1e-6
