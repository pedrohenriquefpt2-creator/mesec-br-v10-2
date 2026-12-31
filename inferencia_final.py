"""Inferência final e comparações complementares do MESEC-BR.

Módulo separado do núcleo e de ``robustez.py``. Usa somente o cache SGS já
existente (via ``robustez.load_cached``) e não altera resultados anteriores.

Cinco blocos, todos com limites declarados:

1. Diebold--Mariano com variância HAC (Newey--West) e correção de
   Harvey--Leybourne--Newbold para erros pseudo-fora-da-amostra sobrepostos.
   Sinal positivo significa perda quadrática maior do AR(1)+tendência que
   do ingênuo. É comparação de acurácia preditiva condicional às origens,
   não teste de causalidade nem garantia para dez/2027.
2. Incerteza das métricas de alerta: moving-block bootstrap temporal dos
   pares (janela pré-recessão, alerta) e intervalo exato de
   Clopper--Pearson para o recall por evento. Há só quatro eventos
   completos; nenhum intervalo transforma isso em validação forte.
3. Quebras estruturais: Wald HAC em datas conhecidas para nível/tendência
   e para a média da variação anualizada; sup-Wald/F de mudança de média
   na variação com p-valor por block bootstrap circular. O nível é muito
   persistente, portanto os testes em nível são frágeis/descritivos.
4. Sensibilidade do ensemble a pesos no simplex e ao horizonte, usando as
   mesmas trajetórias simuladas e quantis ponderados determinísticos.
5. Indicadores alternativos simples em amostra comum trimestral (fins de
   trimestre): nível, variação em 12 meses, gap mensal e gap trimestral.
   AUC/precisão média são rankings históricos ex post; a regra de alerta
   por quantil expansivo usa somente o passado de cada data.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from mesec_br import (
    RECESSOES_CODACE,
    Config,
    add_gap_columns,
    simulate_gap_scenarios,
    trend_analysis,
)
from robustez import LIMIAR_PP, load_cached, previsoes_oos

BASE_DIR = Path(__file__).resolve().parent
SEED = 20261231


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo exato binomial bilateral (Clopper--Pearson)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("k/n inválidos")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def _metrics_y_alert(y: np.ndarray, alert: np.ndarray) -> dict:
    y = np.asarray(y, dtype=bool)
    alert = np.asarray(alert, dtype=bool)
    tp = int(np.sum(y & alert)); fp = int(np.sum(~y & alert))
    fn = int(np.sum(y & ~alert)); tn = int(np.sum(~y & ~alert))
    precision = tp / (tp + fp) if tp + fp else np.nan
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if np.isfinite(precision + sensitivity) and precision + sensitivity > 0
          else np.nan)
    return {
        "n": int(len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "taxa_base": float(np.mean(y)) if len(y) else np.nan,
        "proporcao_alerta": float(np.mean(alert)) if len(y) else np.nan,
        "precisao": float(precision), "sensibilidade": float(sensitivity),
        "especificidade": float(specificity),
        "youden": float(sensitivity + specificity - 1),
        "f1": float(f1),
    }


# ---------------------------------------------------------------------------
# 1) Diebold--Mariano HAC/HLN
# ---------------------------------------------------------------------------

def newey_west_mean(d: Sequence[float], lag: int) -> dict:
    """Média e variância HAC Bartlett de uma série de diferenciais de perda."""
    x = np.asarray(d, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        raise ValueError("Série curta demais para HAC")
    lag = int(max(0, min(lag, n - 1)))
    mean = float(np.mean(x))
    u = x - mean
    long_run = float(np.dot(u, u) / n)
    for j in range(1, lag + 1):
        weight = 1.0 - j / (lag + 1.0)
        gamma = float(np.dot(u[j:], u[:-j]) / n)
        long_run += 2.0 * weight * gamma
    # A variância HAC pode ficar <=0 em amostras extremas; não esconder isso.
    var_mean = long_run / n
    se = math.sqrt(var_mean) if var_mean > 0 else np.nan
    return {"n": n, "media": mean, "variancia_longo_prazo": long_run,
            "erro_padrao_media": se, "lag_hac": lag}


def diebold_mariano(erro_modelo: Sequence[float], erro_benchmark: Sequence[float],
                   horizonte: int, lag_hac: int | None = None) -> dict:
    """DM para perda quadrática; positivo = modelo pior que benchmark.

    Lag primário: ``h-1`` (mínimo usual sob sobreposição de horizontes).
    Reporta estatística DM usual e versão HLN com p-valores t(n-1).
    """
    e1 = np.asarray(erro_modelo, dtype=float)
    e2 = np.asarray(erro_benchmark, dtype=float)
    valid = np.isfinite(e1) & np.isfinite(e2)
    d = e1[valid] ** 2 - e2[valid] ** 2
    n = len(d)
    lag = max(int(horizonte) - 1, 0) if lag_hac is None else int(lag_hac)
    hac = newey_west_mean(d, lag)
    dm = hac["media"] / hac["erro_padrao_media"] if hac["erro_padrao_media"] > 0 else np.nan
    h = int(horizonte)
    hln_factor = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 0.0))
    dm_hln = dm * hln_factor
    return {
        "n_origens": n,
        "horizonte_meses": h,
        "lag_hac": lag,
        "diferencial_medio_perda_quadratica_modelo_menos_ingenuo": hac["media"],
        "erro_padrao_hac": hac["erro_padrao_media"],
        "rmse_modelo": float(np.sqrt(np.mean(e1[valid] ** 2))),
        "rmse_ingenuo": float(np.sqrt(np.mean(e2[valid] ** 2))),
        "estatistica_dm": float(dm),
        "estatistica_dm_hln": float(dm_hln),
        "fator_hln": float(hln_factor),
        "p_bilateral_hln": float(2 * stats.t.sf(abs(dm_hln), df=n - 1)),
        "p_unilateral_modelo_pior_hln": float(stats.t.sf(dm_hln, df=n - 1)),
        "interpretacao": ("Positivo: AR(1)+tendência tem maior perda quadrática "
                          "média que o ingênuo nestas origens sobrepostas."),
    }


def dm_oos(monthly: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    prev = previsoes_oos(monthly, cfg, horizontes=(6, 12, 16))
    rows = []
    for h, part in prev.groupby("horizonte_meses"):
        e_modelo = part["nivel_realizado"] - part["nivel_ar1_tendencia"]
        e_ingenuo = part["nivel_realizado"] - part["nivel_ingenuo"]
        for rotulo, lag in (("primario_h_menos_1", int(h) - 1),
                            ("sensibilidade_2h_menos_2", 2 * (int(h) - 1))):
            rows.append({"especificacao_lag": rotulo,
                         **diebold_mariano(e_modelo, e_ingenuo, int(h), lag)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2) Incerteza das métricas de alerta
# ---------------------------------------------------------------------------

def _window_mask(dates: pd.Series, start: pd.Timestamp, periods: int,
                 freq: str) -> pd.Series:
    offset = pd.DateOffset(months=periods) if freq == "M" else pd.DateOffset(months=3 * periods)
    return (dates >= start - offset) & (dates < start)


def alert_evaluation_frame(df: pd.DataFrame, gap: Sequence[float], window: int,
                           freq: str, threshold: float = LIMIAR_PP) -> pd.DataFrame:
    """Replica a amostra de avaliação de ``evaluate_threshold``.

    Termina antes da última recessão e exclui janelas pré-recessão
    incompletas (1998--1999 e 2001 nas especificações principais).
    """
    d = pd.Series(pd.to_datetime(df["data"])).reset_index(drop=True)
    g = pd.Series(np.asarray(gap, dtype=float)).reset_index(drop=True)
    last_start = max(pd.Timestamp(v[0]) for v in RECESSOES_CODACE.values())
    evaluation = (d < last_start) & g.notna()
    positive = pd.Series(False, index=d.index)
    for start_s, _ in RECESSOES_CODACE.values():
        start = pd.Timestamp(start_s)
        mask = _window_mask(d, start, window, freq)
        positive |= mask
        complete = int(mask.sum()) == window and int((mask & g.notna()).sum()) == window
        if not complete:
            evaluation &= ~mask
    out = pd.DataFrame({
        "data": d[evaluation].to_numpy(),
        "janela_pre_recessao": positive[evaluation].to_numpy(dtype=bool),
        "alerta": (g[evaluation] >= threshold).to_numpy(dtype=bool),
        "gap_pp": g[evaluation].to_numpy(dtype=float),
    })
    return out.reset_index(drop=True)


def moving_block_bootstrap_alert(y: Sequence[bool], alert: Sequence[bool],
                                 block_length: int, n_boot: int = 10_000,
                                 seed: int = SEED) -> dict:
    """Moving-block bootstrap circular dos pares (y, alerta)."""
    y = np.asarray(y, dtype=bool)
    alert = np.asarray(alert, dtype=bool)
    n = len(y)
    if n == 0 or len(alert) != n:
        raise ValueError("y/alerta incompatíveis")
    block = int(max(1, min(block_length, n)))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    yb = y[idx]; ab = alert[idx]
    tp = np.sum(yb & ab, axis=1).astype(float)
    fp = np.sum(~yb & ab, axis=1).astype(float)
    fn = np.sum(yb & ~ab, axis=1).astype(float)
    tn = np.sum(~yb & ~ab, axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        sensitivity = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        youden = sensitivity + specificity - 1
        f1 = np.where(precision + sensitivity > 0,
                      2 * precision * sensitivity / (precision + sensitivity), np.nan)
        base = np.mean(yb, axis=1)
    point = _metrics_y_alert(y, alert)
    result = {"n_periodos": n, "comprimento_bloco": block, "n_bootstrap": n_boot,
              "ponto": point, "metricas": {}}
    for name, values in (("precisao", precision), ("sensibilidade", sensitivity),
                         ("especificidade", specificity), ("youden", youden),
                         ("f1", f1), ("taxa_base", base)):
        finite = values[np.isfinite(values)]
        result["metricas"][name] = {
            "estimativa": point[name],
            "ic95_percentil_inf": float(np.percentile(finite, 2.5)) if len(finite) else np.nan,
            "ic95_percentil_sup": float(np.percentile(finite, 97.5)) if len(finite) else np.nan,
            "erro_padrao_bootstrap": float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
            "fracao_replicas_validas": float(len(finite) / n_boot),
        }
    return result


def alert_uncertainty(monthly: pd.DataFrame, quarterly: pd.DataFrame,
                      cfg: Config) -> tuple[pd.DataFrame, dict]:
    specs = [
        ("mensal_lambda_129600", monthly, cfg.monthly_lambda, cfg.monthly_min_obs,
         cfg.warning_window_months, "M", (12, 24)),
        ("trimestral_lambda_400000", quarterly, cfg.quarterly_lambda,
         cfg.quarterly_min_obs, cfg.warning_window_quarters, "Q", (4, 8)),
    ]
    rows: list[dict] = []
    summary: dict = {}
    for name, df, lamb, burn_in, window, freq, blocks in specs:
        frame = add_gap_columns(df, "credito_pib", lamb, burn_in, "inf")
        ev = alert_evaluation_frame(df, frame["inf_gap_pp_1s"], window, freq)
        # Recall por evento completo e intervalo exato (eventos não são iid).
        from mesec_br import evaluate_threshold
        ev_result = evaluate_threshold(df["data"], frame["inf_gap_pp_1s"],
                                       LIMIAR_PP, RECESSOES_CODACE, window, freq)
        k = int(ev_result["eventos_sinalizados_completos"])
        n_events = int(ev_result["eventos_completos"])
        cp_lo, cp_hi = clopper_pearson(k, n_events)
        complete = [e for e in ev_result["eventos"] if e["janela_completa"]]
        loo = []
        for omitted in complete:
            rest = [e for e in complete if e is not omitted]
            loo.append(sum(e["sinalizado"] for e in rest) / len(rest))
        summary[name] = {
            "amostra_avaliacao": {
                "inicio": str(pd.Timestamp(ev["data"].min()).date()),
                "fim": str(pd.Timestamp(ev["data"].max()).date()),
                "n_periodos": int(len(ev)),
            },
            "recall_eventos": {
                "sinalizados": k, "eventos_completos": n_events,
                "estimativa": k / n_events,
                "ic95_clopper_pearson": [cp_lo, cp_hi],
                "leave_one_event_out_min": float(min(loo)),
                "leave_one_event_out_max": float(max(loo)),
                "cautela": ("Intervalo exato trata eventos como Bernoulli "
                            "independentes; com 4 eventos é apenas escala "
                            "de incerteza, não validação."),
            },
            "bootstrap_blocos": {},
        }
        for block in blocks:
            boot = moving_block_bootstrap_alert(
                ev["janela_pre_recessao"], ev["alerta"], block)
            summary[name]["bootstrap_blocos"][str(block)] = boot
            for metric, vals in boot["metricas"].items():
                rows.append({
                    "especificacao": name, "metrica": metric,
                    "comprimento_bloco_periodos": block,
                    "n_periodos": len(ev), **vals,
                })
        rows.append({
            "especificacao": name, "metrica": "recall_eventos_completos",
            "comprimento_bloco_periodos": np.nan, "n_periodos": n_events,
            "estimativa": k / n_events,
            "ic95_percentil_inf": cp_lo, "ic95_percentil_sup": cp_hi,
            "erro_padrao_bootstrap": np.nan, "fracao_replicas_validas": np.nan,
        })
    return pd.DataFrame(rows), summary


# ---------------------------------------------------------------------------
# 3) Quebras estruturais
# ---------------------------------------------------------------------------

def _hac_wald(y: np.ndarray, X: np.ndarray, restriction_idx: Sequence[int],
              hac_lags: int = 12) -> dict:
    model = sm.OLS(y, X).fit(cov_type="HAC",
                              cov_kwds={"maxlags": hac_lags, "use_correction": True})
    idx = list(restriction_idx)
    beta = np.asarray(model.params)[idx]
    cov = np.asarray(model.cov_params())[np.ix_(idx, idx)]
    wald = float(beta @ np.linalg.solve(cov, beta))
    q = len(idx)
    return {
        "estatistica_wald": wald,
        "graus_liberdade": q,
        "estatistica_f_equivalente": wald / q,
        "p_qui_quadrado": float(stats.chi2.sf(wald, q)),
        "p_f_aproximado": float(stats.f.sf(wald / q, q, int(model.df_resid))),
        "n_obs": int(model.nobs),
        "coeficientes_restritos": [float(v) for v in beta],
    }


def structural_breaks(monthly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sample = monthly[(monthly["data"] >= "2004-01-01")
                     & (monthly["data"] <= "2019-12-01")].reset_index(drop=True)
    dates = sample["data"]
    y = sample["credito_pib"].to_numpy(dtype=float)
    t = np.arange(len(sample), dtype=float) / 12.0
    break_dates = [pd.Timestamp("2009-01-01"), pd.Timestamp("2014-01-01"),
                   pd.Timestamp("2017-01-01")]
    rows: list[dict] = []

    # Nível/tendência: intercepto + tendência + deslocamentos de nível/inclinação.
    def level_design(active_breaks: Sequence[pd.Timestamp]) -> tuple[np.ndarray, list[int]]:
        cols = [np.ones(len(sample)), t]
        restricted = []
        for b in active_breaks:
            tb = float(np.flatnonzero(dates >= b)[0]) / 12.0
            d = (dates >= b).to_numpy(dtype=float)
            restricted.extend([len(cols), len(cols) + 1])
            cols.extend([d, d * (t - tb)])
        return np.column_stack(cols), restricted

    for label, active in [("conjuntas_2009_2014_2017", break_dates)] + [
            (f"individual_{b.year}", [b]) for b in break_dates]:
        X, idx = level_design(active)
        wald = _hac_wald(y, X, idx, 12)
        # Não reportar p-valor em nível: com resíduos quase integrados, o HAC
        # produz precisão espúria. A estatística fica só como diagnóstico.
        wald["p_qui_quadrado"] = np.nan
        wald["p_f_aproximado"] = np.nan
        rows.append({"familia": "nivel_tendencia_hac12_descritivo", "teste": label,
                     "datas_quebra": ";".join(str(b.date()) for b in active),
                     **wald,
                     "cautela": "Sem p-valor interpretável: resíduos do nível quase integrados."})
        # Somente inclinação (sem deslocamento de nível).
        cols = [np.ones(len(sample)), t]; idx_slope = []
        for b in active:
            tb = float(np.flatnonzero(dates >= b)[0]) / 12.0
            d = (dates >= b).to_numpy(dtype=float)
            idx_slope.append(len(cols)); cols.append(d * (t - tb))
        wald = _hac_wald(y, np.column_stack(cols), idx_slope, 12)
        wald["p_qui_quadrado"] = np.nan
        wald["p_f_aproximado"] = np.nan
        rows.append({"familia": "nivel_somente_inclinacao_hac12_descritivo", "teste": label,
                     "datas_quebra": ";".join(str(b.date()) for b in active),
                     **wald,
                     "cautela": "Sem p-valor interpretável: resíduos do nível quase integrados."})

    # Variação anualizada: média por regime = inclinação média do nível.
    dy = 12.0 * np.diff(y)
    dy_dates = dates.iloc[1:].reset_index(drop=True)
    segment_bounds = [pd.Timestamp("2004-01-01")] + break_dates + [pd.Timestamp("2020-01-01")]
    segment_means = {}
    for a, b in zip(segment_bounds[:-1], segment_bounds[1:]):
        mask = (dy_dates >= a) & (dy_dates < b)
        segment_means[f"{a.year}-{b.year - 1}"] = {
            "media_variacao_anualizada_pp_ano": float(np.mean(dy[mask.to_numpy()])),
            "n_meses": int(mask.sum()),
        }

    def diff_design(active_breaks: Sequence[pd.Timestamp]) -> tuple[np.ndarray, list[int]]:
        cols = [np.ones(len(dy))]; idx = []
        for b in active_breaks:
            idx.append(len(cols))
            cols.append((dy_dates >= b).to_numpy(dtype=float))
        return np.column_stack(cols), idx

    for label, active in [("conjuntas_2009_2014_2017", break_dates)] + [
            (f"individual_{b.year}", [b]) for b in break_dates]:
        X, idx = diff_design(active)
        rows.append({"familia": "variacao_anualizada_media_hac12", "teste": label,
                     "datas_quebra": ";".join(str(b.date()) for b in active),
                     **_hac_wald(dy, X, idx, 12),
                     "cautela": "Datas conhecidas/ex post; não é busca de quebra."})

    sup = sup_mean_shift(dy, dy_dates, trim=36, block_length=12,
                         n_boot=1_999, seed=SEED)
    rows.append({"familia": "variacao_anualizada_sup_media_block_bootstrap",
                 "teste": "sup_f_data_desconhecida_trim36",
                 "datas_quebra": sup["data_quebra_estimada"],
                 "estatistica_wald": sup["estatistica_sup_f"],
                 "graus_liberdade": 1,
                 "estatistica_f_equivalente": sup["estatistica_sup_f"],
                 "p_qui_quadrado": np.nan,
                 "p_f_aproximado": sup["p_block_bootstrap"],
                 "n_obs": sup["n_obs"],
                 "coeficientes_restritos": [sup["diferenca_medias_depois_menos_antes"]],
                 "cautela": sup["cautela"]})
    summary = {"medias_segmentos_variacao_anualizada": segment_means,
               "sup_mudanca_media": sup,
               "leitura": ("Quebras em nível são descritivas pela persistência; "
                           "a evidência mais defensável é mudança de média "
                           "da variação/inclinação, ainda com datas ex post.")}
    return pd.DataFrame(rows), summary


def _sup_f_mean_shift(y: np.ndarray, trim: int) -> tuple[float, int]:
    """Maior F clássico de mudança de média, com trimming nas pontas."""
    n = len(y)
    total_ss = float(np.sum((y - np.mean(y)) ** 2))
    best_f, best_k = -np.inf, trim
    csum = np.cumsum(y)
    for k in range(trim, n - trim + 1):  # k obs. antes da quebra
        m1 = csum[k - 1] / k
        m2 = (csum[-1] - csum[k - 1]) / (n - k)
        ss_within = float(np.sum((y[:k] - m1) ** 2) + np.sum((y[k:] - m2) ** 2))
        f_stat = (total_ss - ss_within) / (ss_within / (n - 2)) if ss_within > 0 else np.inf
        if f_stat > best_f:
            best_f, best_k = float(f_stat), int(k)
    return best_f, best_k


def sup_mean_shift(y: Sequence[float], dates: Sequence[pd.Timestamp], trim: int = 36,
                   block_length: int = 12, n_boot: int = 1_999,
                   seed: int = SEED) -> dict:
    y = np.asarray(y, dtype=float)
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    observed, k = _sup_f_mean_shift(y, trim)
    # Nulo: média constante; resíduos reamostrados em blocos circulares.
    resid = y - np.mean(y)
    rng = np.random.default_rng(seed)
    n = len(y); block = int(min(block_length, n))
    n_blocks = int(math.ceil(n / block))
    exceed = 0
    for _ in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).reshape(-1)[:n]
        stat, _ = _sup_f_mean_shift(np.mean(y) + resid[idx], trim)
        exceed += int(stat >= observed)
    return {
        "n_obs": n, "trim_meses": trim, "comprimento_bloco_bootstrap": block,
        "n_bootstrap": n_boot,
        "estatistica_sup_f": observed,
        "indice_quebra": k,
        "data_quebra_estimada": str(d.iloc[k].date()),
        "media_antes_pp_ano": float(np.mean(y[:k])),
        "media_depois_pp_ano": float(np.mean(y[k:])),
        "diferenca_medias_depois_menos_antes": float(np.mean(y[k:]) - np.mean(y[:k])),
        "p_block_bootstrap": float((1 + exceed) / (n_boot + 1)),
        "cautela": ("Data selecionada pelo máximo; p por block bootstrap sob "
                    "média constante. Não prova quebra única nem causalidade."),
    }


# ---------------------------------------------------------------------------
# 4) Sensibilidade do ensemble
# ---------------------------------------------------------------------------

def weighted_quantile(values: Sequence[float], weights: Sequence[float],
                      q: float) -> float:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) != len(w) or np.sum(w) <= 0 or not 0 <= q <= 1:
        raise ValueError("valores/pesos/quantil inválidos")
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[min(int(np.searchsorted(cdf, q, side="left")), len(v) - 1)])


def simplex_weights(n_scenarios: int = 3, step: float = 0.25) -> list[tuple[float, ...]]:
    units = int(round(1 / step))
    combos = []
    for parts in itertools.product(range(units + 1), repeat=n_scenarios):
        if sum(parts) == units:
            combos.append(tuple(p / units for p in parts))
    return combos


def ensemble_sensitivity(monthly: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    frame = add_gap_columns(monthly, "credito_pib", cfg.monthly_lambda,
                            cfg.monthly_min_obs, "mensal")
    trend = trend_analysis(monthly, cfg)
    slopes = {
        "base_beta_2004_2019": float(trend["principal_hac12"]["beta"]),
        "quebra_beta_zero": 0.0,
        "beta_pre_2014": float(trend["inclinacoes_segmentos"]["2004-2014-03"]["beta"]),
    }
    current_trend = float(frame["mensal_tendencia_1s"].iloc[-1])
    current_gap = float(frame["mensal_gap_pp_1s"].iloc[-1])
    max_horizon = 28  # ago/2026 -> dez/2028
    sim = simulate_gap_scenarios(
        frame["mensal_gap_pp_1s"].dropna().to_numpy(), current_gap,
        current_trend, slopes, max_horizon, cfg.n_simulations, cfg.seed)
    levels = sim["nivel_trajetorias"]
    names = list(slopes)
    horizons = (6, 12, 16, 24, 28)
    weight_sets = [("iguais", (1 / 3, 1 / 3, 1 / 3))]
    weight_sets += [(f"simplex_{w[0]:.2f}_{w[1]:.2f}_{w[2]:.2f}", w)
                    for w in simplex_weights(3, 0.25)]
    rows = []
    start = pd.Timestamp(cfg.sample_end)
    for label, weights in weight_sets:
        # Peso por trajetória: w_cenario / n_sim, sem reamostrar contagens.
        traj_weights = np.concatenate([
            np.full(len(levels[name]), weights[i] / len(levels[name]))
            for i, name in enumerate(names)])
        for h in horizons:
            values = np.concatenate([levels[name][:, h] for name in names])
            date = start + pd.DateOffset(months=int(h))
            p05 = weighted_quantile(values, traj_weights, 0.05)
            median = weighted_quantile(values, traj_weights, 0.50)
            p95 = weighted_quantile(values, traj_weights, 0.95)
            rows.append({
                "rotulo_pesos": label,
                "peso_base": weights[0], "peso_quebra_zero": weights[1],
                "peso_pre_2014": weights[2],
                "horizonte_meses": h, "data_alvo": str(date.date()),
                "mediana": median, "p05": p05, "p95": p95,
                "largura_p95_menos_p05": p95 - p05,
                "prob_nivel_maior_igual_57_5": float(
                    np.sum(traj_weights[values >= 57.5])),
                "prob_nivel_maior_igual_60": float(
                    np.sum(traj_weights[values >= 60.0])),
            })
    out = pd.DataFrame(rows)
    dec27 = out[out["horizonte_meses"] == 16]
    simplex = dec27[dec27["rotulo_pesos"] != "iguais"]
    equal = dec27[dec27["rotulo_pesos"] == "iguais"].iloc[0]
    summary = {
        "inclinacoes_pp_ano": slopes,
        "dez_2027_pesos_iguais": {
            "mediana": float(equal["mediana"]), "p05": float(equal["p05"]),
            "p95": float(equal["p95"]),
            "largura": float(equal["largura_p95_menos_p05"]),
        },
        "dez_2027_simplex_passo_0_25": {
            "n_combinacoes": int(len(simplex)),
            "mediana_min": float(simplex["mediana"].min()),
            "mediana_max": float(simplex["mediana"].max()),
            "p05_min": float(simplex["p05"].min()),
            "p95_max": float(simplex["p95"].max()),
            "largura_min": float(simplex["largura_p95_menos_p05"].min()),
            "largura_max": float(simplex["largura_p95_menos_p05"].max()),
        },
        "cautela": ("Pesos são escolhas de cenário, não probabilidades "
                    "estimadas; intervalo p05--p95 não é IC calibrado."),
    }
    return out, summary


# ---------------------------------------------------------------------------
# 5) Indicadores alternativos simples
# ---------------------------------------------------------------------------

def auc_score(y: Sequence[bool], score: Sequence[float]) -> float:
    """AUC Mann--Whitney com empates (maior score = mais alerta)."""
    y = np.asarray(y, dtype=bool); s = np.asarray(score, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    rank_pos = np.sum(ranks[:len(pos)])
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def average_precision(y: Sequence[bool], score: Sequence[float]) -> float:
    y = np.asarray(y, dtype=bool); s = np.asarray(score, dtype=float)
    valid = np.isfinite(s); y, s = y[valid], s[valid]
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted)
    precision_at_k = tp_cum / np.arange(1, len(y) + 1)
    return float(np.sum(precision_at_k[y_sorted]) / y.sum())


def expanding_quantile_alerts(score: Sequence[float], quantile: float = 0.80,
                              min_history: int = 20) -> np.ndarray:
    """Alerta se score atual supera quantil somente do passado."""
    s = np.asarray(score, dtype=float)
    alerts = np.full(len(s), False)
    available = np.zeros(len(s), dtype=bool)
    for i in range(len(s)):
        history = s[:i][np.isfinite(s[:i])]
        if np.isfinite(s[i]) and len(history) >= min_history:
            available[i] = True
            alerts[i] = s[i] > np.quantile(history, quantile)
    return alerts, available


def alternative_indicators(monthly: pd.DataFrame, quarterly: pd.DataFrame,
                           cfg: Config) -> tuple[pd.DataFrame, dict]:
    m = add_gap_columns(monthly, "credito_pib", cfg.monthly_lambda,
                        cfg.monthly_min_obs, "mensal").copy()
    m["variacao_12m_pp"] = m["credito_pib"] - m["credito_pib"].shift(12)
    q = add_gap_columns(quarterly, "credito_pib", cfg.quarterly_lambda,
                        cfg.quarterly_min_obs, "trimestral")
    common = m[m["data"].dt.month.isin([3, 6, 9, 12])][
        ["data", "credito_pib", "variacao_12m_pp", "mensal_gap_pp_1s"]].merge(
        q[["data", "trimestral_gap_pp_1s"]], on="data", how="inner")
    indicators = {
        "nivel_credito_pib": ("credito_pib", 50.0),
        "variacao_12m_pp": ("variacao_12m_pp", 2.0),
        "gap_mensal_pp": ("mensal_gap_pp_1s", 2.0),
        "gap_trimestral_pp": ("trimestral_gap_pp_1s", 2.0),
    }
    # Amostra comum de avaliação: mesma lógica trimestral (janela 8 trim.).
    ev = alert_evaluation_frame(
        common, common["trimestral_gap_pp_1s"], cfg.warning_window_quarters, "Q")
    common = common.merge(ev[["data", "janela_pre_recessao"]], on="data", how="inner")
    common = common.dropna(subset=[c for c, _ in indicators.values()]).reset_index(drop=True)
    y = common["janela_pre_recessao"].to_numpy(dtype=bool)

    # Eventos completos na grade trimestral comum.
    complete_events = []
    for name, (start_s, _) in RECESSOES_CODACE.items():
        start = pd.Timestamp(start_s)
        mask = _window_mask(common["data"], start, cfg.warning_window_quarters, "Q")
        # Completo no desenho trimestral principal: 2003 em diante aqui.
        if int(mask.sum()) == cfg.warning_window_quarters and start >= pd.Timestamp("2003-01-01"):
            complete_events.append((name, mask.to_numpy(dtype=bool)))

    rows = []
    for indicator, (col, fixed_threshold) in indicators.items():
        score = common[col].to_numpy(dtype=float)
        for rule, alert, available in [
            ("limiar_fixo_predeclarado", score >= fixed_threshold,
             np.ones(len(common), dtype=bool)),
            ("quantil_expansivo_80_passado", *expanding_quantile_alerts(score)),
        ]:
            yy, aa = y[available], alert[available]
            metrics = _metrics_y_alert(yy, aa)
            # Recall de eventos só onde a regra está disponível na janela.
            event_hits, event_total = 0, 0
            for _, mask in complete_events:
                usable = mask & available
                if usable.sum() == mask.sum():
                    event_total += 1
                    event_hits += int(np.any(alert[usable]))
            rows.append({
                "indicador": indicator, "regra_alerta": rule,
                "limiar_fixo": fixed_threshold if rule.startswith("limiar") else np.nan,
                "inicio_avaliacao": str(pd.Timestamp(common.loc[available, "data"].min()).date()),
                "fim_avaliacao": str(pd.Timestamp(common.loc[available, "data"].max()).date()),
                "auc_ranking_historico": auc_score(y, score),
                "precisao_media_ranking_historico": average_precision(y, score),
                **metrics,
                "eventos_sinalizados": event_hits,
                "eventos_completos_avaliaveis": event_total,
                "recall_eventos": event_hits / event_total if event_total else np.nan,
            })
    out = pd.DataFrame(rows)
    summary = {
        "amostra_comum": {
            "frequencia": "fins de trimestre",
            "inicio": str(pd.Timestamp(common["data"].min()).date()),
            "fim": str(pd.Timestamp(common["data"].max()).date()),
            "n_trimestres": int(len(common)),
            "taxa_base_janela_24m": float(np.mean(y)),
            "eventos_completos": [name for name, _ in complete_events],
        },
        "cautela": ("AUC/precisão média usam rótulos Codace ex post na mesma "
                    "história; regra expansiva evita vazamento do limiar, "
                    "mas continua com poucos eventos e janelas sobrepostas."),
    }
    return out, summary


# ---------------------------------------------------------------------------
# Execução e relatório
# ---------------------------------------------------------------------------

def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def write_report(path: Path, dm: pd.DataFrame, alert_summary: dict,
                 breaks_summary: dict, ensemble_summary: dict,
                 indicators: pd.DataFrame, indicator_summary: dict) -> None:
    dm_primary = dm[dm["especificacao_lag"] == "primario_h_menos_1"]
    lines = [
        "# Inferência final MESEC-BR — resultados e limites",
        "",
        "Módulo: `inferencia_final.py` (somente cache SGS; sem download).",
        "Saídas: `output/results_inferencia_final.json` e CSVs `output/inferencia_*.csv`.",
        "",
        "## 1. Diebold–Mariano HAC/HLN (AR(1)+tendência vs. ingênuo)",
        "",
    ]
    for _, r in dm_primary.iterrows():
        lines.append(
            f"- {int(r['horizonte_meses'])} meses: RMSE {_fmt(r['rmse_modelo'],2)} vs. "
            f"{_fmt(r['rmse_ingenuo'],2)}; DM-HLN={_fmt(r['estatistica_dm_hln'],2)}, "
            f"p bilateral={_fmt(r['p_bilateral_hln'],4)}, "
            f"p unilateral (modelo pior)={_fmt(r['p_unilateral_modelo_pior_hln'],4)} "
            f"(n={int(r['n_origens'])}, lag HAC={int(r['lag_hac'])}).")
    lines += [
        "",
        "Leitura: sinal positivo = modelo pior. Origens mensais sobrepostas e",
        "comparação condicional; não é garantia sobre dez/2027.",
        "",
        "## 2. Incerteza das métricas de alerta (limiar 2 p.p.)",
        "",
    ]
    for name, vals in alert_summary.items():
        rec = vals["recall_eventos"]
        block_key = sorted(vals["bootstrap_blocos"], key=int)[-1]
        boot = vals["bootstrap_blocos"][block_key]["metricas"]
        lines.append(
            f"- {name}: recall {rec['sinalizados']}/{rec['eventos_completos']} "
            f"(IC95 exato {_fmt(rec['ic95_clopper_pearson'][0],3)}–"
            f"{_fmt(rec['ic95_clopper_pearson'][1],3)}); precisão "
            f"{_fmt(boot['precisao']['estimativa'],3)} "
            f"[bloco {block_key}: {_fmt(boot['precisao']['ic95_percentil_inf'],3)}–"
            f"{_fmt(boot['precisao']['ic95_percentil_sup'],3)}]; Youden "
            f"{_fmt(boot['youden']['estimativa'],3)} "
            f"[{_fmt(boot['youden']['ic95_percentil_inf'],3)}–"
            f"{_fmt(boot['youden']['ic95_percentil_sup'],3)}].")
    sup = breaks_summary["sup_mudanca_media"]
    lines += [
        "",
        "Com quatro eventos completos, os intervalos são largos por construção;",
        "o bootstrap em blocos não cria eventos novos nem valida o limiar.",
        "",
        "## 3. Quebras estruturais",
        "",
        f"- Médias da variação anualizada por segmento: " + "; ".join(
            f"{k}={_fmt(v['media_variacao_anualizada_pp_ano'],2)} p.p./ano"
            for k, v in breaks_summary["medias_segmentos_variacao_anualizada"].items()) + ".",
        f"- Sup-F de mudança de média da variação: quebra estimada em "
        f"{sup['data_quebra_estimada']}, médias {_fmt(sup['media_antes_pp_ano'],2)} → "
        f"{_fmt(sup['media_depois_pp_ano'],2)} p.p./ano, "
        f"p block-bootstrap={_fmt(sup['p_block_bootstrap'],4)}.",
        "- Wald HAC conjunto na variação (2009/2014/2017) e testes individuais",
        "  estão no CSV. Em nível, p-valores são omitidos de propósito: resíduos",
        "  quase integrados gerariam precisão espúria. Datas são ex post.",
        "",
        "## 4. Sensibilidade do ensemble",
        "",
        f"- Dez/2027, pesos iguais: mediana {_fmt(ensemble_summary['dez_2027_pesos_iguais']['mediana'],2)}%, "
        f"p05–p95 [{_fmt(ensemble_summary['dez_2027_pesos_iguais']['p05'],2)}%; "
        f"{_fmt(ensemble_summary['dez_2027_pesos_iguais']['p95'],2)}%].",
        f"- No simplex com passo 0,25, a mediana de dez/2027 varia de "
        f"{_fmt(ensemble_summary['dez_2027_simplex_passo_0_25']['mediana_min'],2)}% a "
        f"{_fmt(ensemble_summary['dez_2027_simplex_passo_0_25']['mediana_max'],2)}%; "
        f"largura p05–p95 de {_fmt(ensemble_summary['dez_2027_simplex_passo_0_25']['largura_min'],2)} "
        f"a {_fmt(ensemble_summary['dez_2027_simplex_passo_0_25']['largura_max'],2)} p.p.",
        "- Pesos são cenários declarados, não probabilidades estimadas.",
        "",
        "## 5. Indicadores alternativos (amostra comum trimestral)",
        "",
        f"Amostra: {indicator_summary['amostra_comum']['inicio']} a "
        f"{indicator_summary['amostra_comum']['fim']}, "
        f"n={indicator_summary['amostra_comum']['n_trimestres']} trimestres, "
        f"taxa-base={_fmt(indicator_summary['amostra_comum']['taxa_base_janela_24m'],3)}.",
        "",
    ]
    for _, r in indicators.iterrows():
        lines.append(
            f"- {r['indicador']} / {r['regra_alerta']}: AUC={_fmt(r['auc_ranking_historico'],3)}, "
            f"precisão média={_fmt(r['precisao_media_ranking_historico'],3)}, "
            f"precisão={_fmt(r['precisao'],3)}, sensibilidade={_fmt(r['sensibilidade'],3)}, "
            f"Youden={_fmt(r['youden'],3)}, alerta={_fmt(r['proporcao_alerta'],3)}, "
            f"eventos={int(r['eventos_sinalizados'])}/{int(r['eventos_completos_avaliaveis'])}.")
    lines += [
        "",
        "AUC/precisão média são rankings históricos com rótulos ex post. A regra",
        "por quantil expansivo usa só o passado para o limiar, mas poucos eventos",
        "e janelas sobrepostas impedem declarar um indicador vencedor operacional.",
        "",
        "## Limitações centrais",
        "",
        "- Quatro recessões completas; recall muda 25 p.p. por evento.",
        "- Janelas pré-recessão e erros OOS mensais são sobrepostos.",
        "- DM/HAC não corrige seleção de modelo nem quebras futuras.",
        "- Quebras em nível têm inferência frágil por persistência extrema.",
        "- Ensemble continua cenário mecânico, não previsão calibrada.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config | None = None) -> dict:
    monthly, quarterly, cfg = load_cached(cfg)
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)

    dm = dm_oos(monthly, cfg)
    alert_table, alert_summary = alert_uncertainty(monthly, quarterly, cfg)
    breaks_table, breaks_summary = structural_breaks(monthly)
    ensemble_table, ensemble_summary = ensemble_sensitivity(monthly, cfg)
    indicators_table, indicators_summary = alternative_indicators(
        monthly, quarterly, cfg)

    files = {
        "diebold_mariano": out / "inferencia_diebold_mariano.csv",
        "alerta_incerteza": out / "inferencia_alerta_incerteza.csv",
        "quebras": out / "inferencia_quebras.csv",
        "ensemble_sensibilidade": out / "inferencia_ensemble_sensibilidade.csv",
        "indicadores": out / "inferencia_indicadores.csv",
        "json": out / "results_inferencia_final.json",
        "relatorio": BASE_DIR / "INFERENCIA_FINAL_RESULTADOS.md",
    }
    dm.to_csv(files["diebold_mariano"], index=False)
    alert_table.to_csv(files["alerta_incerteza"], index=False)
    breaks_table.to_csv(files["quebras"], index=False)
    ensemble_table.to_csv(files["ensemble_sensibilidade"], index=False)
    indicators_table.to_csv(files["indicadores"], index=False)
    write_report(files["relatorio"], dm, alert_summary, breaks_summary,
                 ensemble_summary, indicators_table, indicators_summary)

    result = {
        "metodos_e_limites": {
            "dados": "Somente cache SGS em data/; nenhum download.",
            "diebold_mariano": "Perda quadrática, HAC Bartlett lag h-1 primário, correção HLN.",
            "alerta": "Block bootstrap temporal + Clopper-Pearson; só 4 eventos completos.",
            "quebras": "Wald HAC datas conhecidas + sup-F variação com block bootstrap.",
            "ensemble": "Mesmas trajetórias; quantis ponderados no simplex de pesos.",
            "indicadores": "Amostra comum trimestral; quantil expansivo sem vazamento.",
        },
        "diebold_mariano": dm.to_dict("records"),
        "alerta_incerteza_resumo": alert_summary,
        "alerta_incerteza": alert_table.to_dict("records"),
        "quebras_resumo": breaks_summary,
        "quebras": breaks_table.to_dict("records"),
        "ensemble_resumo": ensemble_summary,
        "ensemble_sensibilidade": ensemble_table.to_dict("records"),
        "indicadores_resumo": indicators_summary,
        "indicadores": indicators_table.to_dict("records"),
        "arquivos": {k: str(v) for k, v in files.items()},
    }
    files["json"].write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return result


if __name__ == "__main__":
    resultado = run()
    print(json.dumps(_jsonable({
        "diebold_mariano": resultado["diebold_mariano"],
        "alerta": resultado["alerta_incerteza_resumo"],
        "quebras": resultado["quebras_resumo"],
        "ensemble": resultado["ensemble_resumo"],
        "indicadores": resultado["indicadores"],
    }), ensure_ascii=False, indent=2))
