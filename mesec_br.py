"""MESEC-BR corrigido (núcleo empírico).

Correções em relação à v10.2:
* gap principal em pontos percentuais (p.p.), como no BIS/BCBS;
* gap relativo mantido apenas como série legada de comparação;
* lambda mensal principal de Ravn-Uhlig (129600), com sensibilidades;
* versão trimestral tipo BIS (lambda=400000) separada da mensal;
* métricas mensais coerentes, taxa-base, episódios e validação temporal;
* tendência com erros-padrão HAC e diagnósticos;
* bootstrap AR(1) com intercepto e incerteza paramétrica;
* ensemble calculado pela mistura das trajetórias, não pela média de quantis;
* download/cache das séries SGS, hash SHA-256 e validação de contrato.

Este módulo é o núcleo corrigido. As extensões redesenhadas ficam em
``extensoes.py`` e podem ser executadas com ``--extensions``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller, kpss

__version__ = "11.0.0"
logger = logging.getLogger("MESEC-BR-corrigido")

RECESSOES_CODACE: dict[str, tuple[str, str]] = {
    "1998-1999": ("1998-11-01", "1999-03-01"),
    "2001": ("2001-03-01", "2001-12-01"),
    "2003": ("2003-06-01", "2003-12-01"),
    "2008-2009": ("2008-10-01", "2009-03-01"),
    "2014-2016": ("2014-04-01", "2016-12-01"),
    "2020": ("2020-03-01", "2020-06-01"),
}


@dataclass(frozen=True)
class Config:
    sample_end: str = "2026-08-01"
    projection_end: str = "2027-12-01"
    trend_start: str = "2004-01-01"
    trend_end: str = "2019-12-01"
    monthly_lambda: float = 129_600.0
    monthly_lambdas_sensitivity: tuple[float, ...] = (1_600.0, 129_600.0, 32_400_000.0)
    quarterly_lambda: float = 400_000.0
    monthly_min_obs: int = 60
    quarterly_min_obs: int = 20
    warning_window_months: int = 24
    warning_window_quarters: int = 8
    threshold_grid_pp: tuple[float, ...] = tuple(np.round(np.arange(0.0, 10.01, 0.25), 2))
    n_simulations: int = 5_000
    seed: int = 42
    data_dir: Path = Path("data")
    output_dir: Path = Path("output")


# ---------------------------------------------------------------------------
# Dados SGS/BCB
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_sgs_series(code: int, start: str, end: str, data_dir: Path,
                     refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Baixa uma série mensal do SGS e mantém cache CSV auditável."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / f"sgs_{code}.csv"
    meta_path = data_dir / f"sgs_{code}.metadata.json"

    if refresh or not cache.exists():
        params = urllib.parse.urlencode({
            "formato": "json",
            "dataInicial": pd.Timestamp(start).strftime("%d/%m/%Y"),
            "dataFinal": pd.Timestamp(end).strftime("%d/%m/%Y"),
        })
        url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?{params}"
        request = urllib.request.Request(url, headers={"User-Agent": "MESEC-BR/11.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not payload:
            raise ValueError(f"SGS retornou série vazia para o código {code}")
        df = pd.DataFrame(payload)
        df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="raise")
        df = df[["data", "valor"]].sort_values("data").reset_index(drop=True)
        df.to_csv(cache, index=False)
        metadata = {
            "codigo_sgs": code,
            "url": url,
            "inicio_solicitado": start,
            "fim_solicitado": end,
            "extraido_em": pd.Timestamp.now(tz="America/Fortaleza").isoformat(),
            "arquivo_cache": str(cache),
        }
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        df = pd.read_csv(cache, parse_dates=["data"])
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    df = df[(df["data"] >= pd.Timestamp(start)) & (df["data"] <= pd.Timestamp(end))].copy()
    df = df.sort_values("data").reset_index(drop=True)
    if df["data"].duplicated().any():
        raise ValueError(f"Datas duplicadas na série SGS {code}")
    expected = pd.date_range(df["data"].min(), df["data"].max(), freq="MS")
    missing = expected.difference(df["data"])
    metadata.update({
        "sha256_cache": sha256_file(cache),
        "n_obs": int(len(df)),
        "inicio": df["data"].min().date().isoformat(),
        "fim": df["data"].max().date().isoformat(),
        "meses_faltantes": [d.date().isoformat() for d in missing],
    })
    return df, metadata


def load_and_validate_data(cfg: Config, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    credito_pib, meta_20622 = fetch_sgs_series(
        20622, "1995-07-01", cfg.sample_end, cfg.data_dir, refresh)
    credito, meta_20539 = fetch_sgs_series(
        20539, "2003-02-01", cfg.sample_end, cfg.data_dir, refresh)
    pib, meta_4382 = fetch_sgs_series(
        4382, "2003-02-01", cfg.sample_end, cfg.data_dir, refresh)

    df = credito_pib.rename(columns={"valor": "credito_pib"}).copy()
    contrato = (
        credito.rename(columns={"valor": "credito_total"})
        .merge(pib.rename(columns={"valor": "pib_12m"}), on="data", how="inner")
        .merge(df, on="data", how="inner")
    )
    contrato["credito_pib_calculado"] = contrato["credito_total"] / contrato["pib_12m"] * 100
    contrato["diferenca_pp"] = contrato["credito_pib_calculado"] - contrato["credito_pib"]

    validation = {
        "series": {"20622": meta_20622, "20539": meta_20539, "4382": meta_4382},
        "contrato_20539_4382_vs_20622": {
            "n_obs": int(len(contrato)),
            "inicio": contrato["data"].min().date().isoformat(),
            "fim": contrato["data"].max().date().isoformat(),
            "diferenca_media_pp": float(contrato["diferenca_pp"].mean()),
            "diferenca_media_absoluta_pp": float(contrato["diferenca_pp"].abs().mean()),
            "diferenca_maxima_absoluta_pp": float(contrato["diferenca_pp"].abs().max()),
            "tolerancia_pp": 0.03,
            "aprovado_tolerancia_003": bool(contrato["diferenca_pp"].abs().max() <= 0.03),
        },
        "ultimo_valor_20622": {
            "data": df["data"].max().date().isoformat(),
            "credito_pib_percent": float(df.loc[df["data"].idxmax(), "credito_pib"]),
        },
    }
    return df, validation


# ---------------------------------------------------------------------------
# Filtro HP e gap
# ---------------------------------------------------------------------------

def hp_trend(y: Sequence[float], lamb: float) -> np.ndarray:
    """Tendência HP resolvendo (I + lambda D'D) tau = y."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return y.copy()
    # D é a matriz de segundas diferenças.
    main = np.ones(n - 2)
    D = sparse.diags([main, -2 * main, main], [0, 1, 2], shape=(n - 2, n), format="csc")
    A = sparse.eye(n, format="csc") + float(lamb) * (D.T @ D)
    return np.asarray(spsolve(A, y), dtype=float)


def hp_one_sided(y: Sequence[float], lamb: float, min_obs: int) -> np.ndarray:
    """Tendência recursiva usando somente observações até t.

    Antes de ``min_obs`` o resultado é NaN. Não substituímos a tendência por
    média móvel, como fazia a v10.2, porque isso mistura dois indicadores.
    """
    y = np.asarray(y, dtype=float)
    trend = np.full(len(y), np.nan)
    for t in range(min_obs - 1, len(y)):
        trend[t] = hp_trend(y[:t + 1], lamb)[-1]
    return trend


def add_gap_columns(df: pd.DataFrame, value_col: str, lamb: float,
                    min_obs: int, prefix: str) -> pd.DataFrame:
    out = df.copy()
    y = out[value_col].to_numpy(dtype=float)
    trend_1s = hp_one_sided(y, lamb, min_obs)
    trend_2s = hp_trend(y, lamb)
    out[f"{prefix}_tendencia_1s"] = trend_1s
    out[f"{prefix}_gap_pp_1s"] = y - trend_1s
    out[f"{prefix}_gap_relativo_percent_1s"] = (y - trend_1s) / trend_1s * 100
    out[f"{prefix}_tendencia_2s"] = trend_2s
    out[f"{prefix}_gap_pp_2s"] = y - trend_2s
    return out


def quarterly_credit(df_monthly: pd.DataFrame) -> pd.DataFrame:
    """Série trimestral por valor de fim de trimestre (mar/jun/set/dez)."""
    q = df_monthly[df_monthly["data"].dt.month.isin([3, 6, 9, 12])].copy()
    return q[["data", "credito_pib"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Avaliação de limiares
# ---------------------------------------------------------------------------

def _window_mask(dates: pd.Series, start: pd.Timestamp, periods: int,
                 freq: str) -> pd.Series:
    offset = pd.DateOffset(months=periods) if freq == "M" else pd.DateOffset(months=3 * periods)
    return (dates >= start - offset) & (dates < start)


def evaluate_threshold(dates: Sequence[pd.Timestamp], gap_pp: Sequence[float],
                       threshold_pp: float, recessions: Mapping[str, tuple[str, str]],
                       window_periods: int, freq: str = "M",
                       exclude_ranges: Sequence[tuple[str, str]] = ()) -> dict:
    """Métricas coerentes por período e por evento.

    A amostra de avaliação termina no mês/trimestre anterior ao início da
    última recessão considerada. Assim, alertas posteriores ao último evento
    não são automaticamente tratados como falsos positivos históricos.
    Janelas sem cobertura completa do gap são marcadas e excluídas do recall
    principal.
    """
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    g = pd.Series(np.asarray(gap_pp, dtype=float)).reset_index(drop=True)
    if not recessions:
        raise ValueError("É necessário ao menos um episódio de recessão")

    last_start = max(pd.Timestamp(v[0]) for v in recessions.values())
    evaluation = (d < last_start) & g.notna()
    for excl_start, excl_end in exclude_ranges:
        evaluation &= ~((d >= pd.Timestamp(excl_start)) & (d <= pd.Timestamp(excl_end)))
    positive = pd.Series(False, index=d.index)
    events: list[dict] = []

    for name, (start_s, end_s) in recessions.items():
        start = pd.Timestamp(start_s)
        mask = _window_mask(d, start, window_periods, freq)
        positive |= mask
        observed = mask & g.notna()
        complete = int(mask.sum()) == window_periods and int(observed.sum()) == window_periods
        first_alert = None
        lead = None
        if observed.any():
            alert_dates = d[observed & (g >= threshold_pp)]
            if not alert_dates.empty:
                first_alert = alert_dates.iloc[0]
                if freq == "M":
                    lead = (start.year - first_alert.year) * 12 + start.month - first_alert.month
                else:
                    lead = ((start.year - first_alert.year) * 12 + start.month - first_alert.month) // 3
        events.append({
            "recessao": name,
            "inicio": start.date().isoformat(),
            "fim": pd.Timestamp(end_s).date().isoformat(),
            "janela_completa": bool(complete),
            "periodos_janela_observados": int(observed.sum()),
            "gap_maximo_pp": float(g[observed].max()) if observed.any() else None,
            "sinalizado": bool(observed.any() and g[observed].max() >= threshold_pp),
            "primeiro_alerta": first_alert.date().isoformat() if first_alert is not None else None,
            "antecedencia_periodos": int(lead) if lead is not None else None,
        })

    for event, (_, (start_s, _)) in zip(events, recessions.items()):
        if not event["janela_completa"]:
            evaluation &= ~_window_mask(d, pd.Timestamp(start_s), window_periods, freq)

    alert = g >= threshold_pp
    tp = int((evaluation & alert & positive).sum())
    fp = int((evaluation & alert & ~positive).sum())
    fn = int((evaluation & ~alert & positive).sum())
    tn = int((evaluation & ~alert & ~positive).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity > 0 else np.nan
    f2 = 5 * precision * sensitivity / (4 * precision + sensitivity) if 4 * precision + sensitivity > 0 else np.nan

    complete_events = [e for e in events if e["janela_completa"]]
    event_recall = (
        sum(e["sinalizado"] for e in complete_events) / len(complete_events)
        if complete_events else np.nan
    )

    # Episódios contíguos de alerta dentro da amostra de avaliação.
    episodes: list[dict] = []
    in_episode = False
    start_idx: Optional[int] = None
    eval_idx = np.flatnonzero(evaluation.to_numpy())
    for pos, idx in enumerate(eval_idx):
        is_alert = bool(alert.iloc[idx])
        contiguous = pos == 0 or idx == eval_idx[pos - 1] + 1
        if is_alert and (not in_episode or not contiguous):
            if in_episode and start_idx is not None:
                episodes.append({"inicio_idx": start_idx, "fim_idx": int(eval_idx[pos - 1])})
            in_episode = True
            start_idx = int(idx)
        elif not is_alert and in_episode:
            episodes.append({"inicio_idx": start_idx, "fim_idx": int(eval_idx[pos - 1])})
            in_episode = False
            start_idx = None
    if in_episode and start_idx is not None:
        episodes.append({"inicio_idx": start_idx, "fim_idx": int(eval_idx[-1])})
    false_episodes = 0
    episode_details = []
    for ep in episodes:
        idx = np.arange(ep["inicio_idx"], ep["fim_idx"] + 1)
        overlaps = bool(positive.iloc[idx].any())
        false_episodes += int(not overlaps)
        episode_details.append({
            "inicio": d.iloc[ep["inicio_idx"]].date().isoformat(),
            "fim": d.iloc[ep["fim_idx"]].date().isoformat(),
            "duracao_periodos": int(len(idx)),
            "sobrepoe_janela_pre_recessao": overlaps,
        })

    n_eval = int(evaluation.sum())
    return {
        "limiar_pp": float(threshold_pp),
        "frequencia": freq,
        "janela_periodos": int(window_periods),
        "n_periodos_avaliacao": n_eval,
        "inicio_avaliacao": d[evaluation].min().date().isoformat() if n_eval else None,
        "fim_avaliacao": d[evaluation].max().date().isoformat() if n_eval else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precisao_periodo": float(precision),
        "sensibilidade_periodo": float(sensitivity),
        "especificidade_periodo": float(specificity),
        "youden_periodo": float(sensitivity + specificity - 1),
        "f1_periodo": float(f1),
        "f2_periodo": float(f2),
        "taxa_base_janelas": float((tp + fn) / n_eval) if n_eval else np.nan,
        "proporcao_periodos_em_alerta": float((tp + fp) / n_eval) if n_eval else np.nan,
        "recall_eventos_janelas_completas": float(event_recall),
        "eventos_completos": int(len(complete_events)),
        "eventos_sinalizados_completos": int(sum(e["sinalizado"] for e in complete_events)),
        "episodios_alerta": int(len(episodes)),
        "episodios_falsos": int(false_episodes),
        "eventos": events,
        "episodios": episode_details,
    }


def threshold_grid(dates, gap_pp, thresholds, recessions, window_periods, freq="M",
                   exclude_ranges=()) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        result = evaluate_threshold(dates, gap_pp, float(threshold), recessions,
                                    window_periods, freq, exclude_ranges)
        rows.append({k: v for k, v in result.items() if k not in {"eventos", "episodios"}})
    return pd.DataFrame(rows)


def choose_threshold(grid: pd.DataFrame, criterion: str = "youden_periodo") -> float:
    valid = grid.dropna(subset=[criterion])
    if valid.empty:
        raise ValueError("Grade sem métrica válida para escolha do limiar")
    # Em empate, escolhe o menor limiar: regra declarada antes do teste.
    best = valid[criterion].max()
    return float(valid.loc[np.isclose(valid[criterion], best), "limiar_pp"].min())


def leave_one_recession_out(dates, gap_pp, thresholds, recessions,
                            window_periods, freq="M") -> list[dict]:
    """Escolhe o limiar sem o episódio testado e avalia esse episódio."""
    output = []
    names = list(recessions)
    for held_out in names:
        train = {k: v for k, v in recessions.items() if k != held_out}
        held_start, held_end = recessions[held_out]
        window_start = pd.Timestamp(held_start) - (
            pd.DateOffset(months=window_periods) if freq == "M"
            else pd.DateOffset(months=3 * window_periods))
        grid = threshold_grid(
            dates, gap_pp, thresholds, train, window_periods, freq,
            exclude_ranges=[(window_start.date().isoformat(), held_end)])
        chosen = choose_threshold(grid, "youden_periodo")
        test = evaluate_threshold(dates, gap_pp, chosen, {held_out: recessions[held_out]},
                                  window_periods, freq)
        event = test["eventos"][0]
        output.append({
            "recessao_excluida_da_calibracao": held_out,
            "limiar_escolhido_pp": chosen,
            "janela_completa": event["janela_completa"],
            "sinalizada_fora_da_calibracao": event["sinalizado"],
            "gap_maximo_pp": event["gap_maximo_pp"],
            "antecedencia_periodos": event["antecedencia_periodos"],
        })
    return output


def chronological_validation(dates, gap_pp, thresholds, recessions,
                             window_periods, freq="M", split_start="2014-01-01") -> dict:
    train = {k: v for k, v in recessions.items() if pd.Timestamp(v[0]) < pd.Timestamp(split_start)}
    test = {k: v for k, v in recessions.items() if pd.Timestamp(v[0]) >= pd.Timestamp(split_start)}
    grid = threshold_grid(dates, gap_pp, thresholds, train, window_periods, freq)
    chosen = choose_threshold(grid, "youden_periodo")
    result = evaluate_threshold(dates, gap_pp, chosen, test, window_periods, freq)
    return {
        "recessoes_treino": list(train),
        "recessoes_teste": list(test),
        "limiar_escolhido_no_treino_pp": chosen,
        "resultado_teste": result,
    }


# ---------------------------------------------------------------------------
# Tendência linear com inferência HAC
# ---------------------------------------------------------------------------

def ols_hac(y: Sequence[float], x: Sequence[float], lags: int = 12) -> dict:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    scores = X * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    cov_hac = xtx_inv @ meat @ xtx_inv
    se_hac = np.sqrt(np.diag(cov_hac))
    # Erro convencional apenas para mostrar o contraste; não é o principal.
    sigma2 = float(resid @ resid / (len(y) - 2))
    se_ols = np.sqrt(np.diag(sigma2 * xtx_inv))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot
    return {
        "intercept": float(beta[0]),
        "beta": float(beta[1]),
        "se_beta_hac": float(se_hac[1]),
        "ic95_beta_hac": [float(beta[1] - 1.96 * se_hac[1]),
                          float(beta[1] + 1.96 * se_hac[1])],
        "se_beta_convencional": float(se_ols[1]),
        "ic95_beta_convencional": [float(beta[1] - 1.96 * se_ols[1]),
                                   float(beta[1] + 1.96 * se_ols[1])],
        "r2": float(r2),
        "sigma_residuo_pp": float(np.std(resid, ddof=1)),
        "residuos": resid,
        "ajustado": X @ beta,
    }


def trend_analysis(df: pd.DataFrame, cfg: Config) -> dict:
    sample = df[(df["data"] >= cfg.trend_start) & (df["data"] <= cfg.trend_end)].copy()
    years = (sample["data"] - sample["data"].min()).dt.days.to_numpy() / 365.25
    y = sample["credito_pib"].to_numpy(dtype=float)
    fits = {f"hac_{lags}": ols_hac(y, years, lags) for lags in (6, 12, 24)}
    main = fits["hac_12"]
    resid = main["residuos"]

    diagnostics: dict[str, object] = {
        "durbin_watson": float(durbin_watson(resid)),
        "autocorrelacao_residuo_lag1": float(np.corrcoef(resid[:-1], resid[1:])[0, 1]),
    }
    try:
        diagnostics["adf_residuos_ct_p"] = float(adfuller(resid, regression="ct", autolag="AIC", result_object=False)[1])
    except Exception as exc:  # diagnóstico não deve derrubar o pipeline
        diagnostics["adf_residuos_ct_erro"] = str(exc)
    try:
        diagnostics["kpss_residuos_ct_p"] = float(kpss(resid, regression="ct", nlags="auto", result_object=False)[1])
    except Exception as exc:
        diagnostics["kpss_residuos_ct_erro"] = str(exc)
    try:
        lb = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
        diagnostics["ljung_box_p"] = {str(int(k)): float(v) for k, v in lb["lb_pvalue"].items()}
    except Exception as exc:
        diagnostics["ljung_box_erro"] = str(exc)

    segments = {}
    for label, start, end in [
        ("2004-2008", "2004-01-01", "2008-12-01"),
        ("2009-2013", "2009-01-01", "2013-12-01"),
        ("2014-2016", "2014-01-01", "2016-12-01"),
        ("2017-2019", "2017-01-01", "2019-12-01"),
        ("2004-2014-03", "2004-01-01", "2014-03-01"),
    ]:
        part = df[(df["data"] >= start) & (df["data"] <= end)]
        t = (part["data"] - part["data"].min()).dt.days.to_numpy() / 365.25
        fit = ols_hac(part["credito_pib"].to_numpy(dtype=float), t, lags=12)
        segments[label] = {k: v for k, v in fit.items() if k not in {"residuos", "ajustado"}}

    return {
        "inicio": sample["data"].min().date().isoformat(),
        "fim": sample["data"].max().date().isoformat(),
        "n_obs": int(len(sample)),
        "principal_hac12": {k: v for k, v in main.items() if k not in {"residuos", "ajustado"}},
        "sensibilidade_hac": {
            k: {kk: vv for kk, vv in v.items() if kk not in {"residuos", "ajustado"}}
            for k, v in fits.items()
        },
        "diagnosticos_residuos": diagnostics,
        "inclinacoes_segmentos": segments,
        "_sample": sample.assign(anos=years, ajustado=main["ajustado"], residuo=resid),
    }


# ---------------------------------------------------------------------------
# Bootstrap AR(1) do gap e ensemble
# ---------------------------------------------------------------------------

def fit_ar1(y: Sequence[float]) -> tuple[float, float, np.ndarray]:
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
    coef = np.linalg.lstsq(X, y[1:], rcond=None)[0]
    resid = y[1:] - X @ coef
    return float(coef[0]), float(coef[1]), resid - resid.mean()


def simulate_gap_scenarios(gap_history_pp: Sequence[float], current_gap_pp: float,
                           current_trend: float, slopes_pp_year: Mapping[str, float],
                           horizon_months: int, n_sim: int, seed: int) -> dict:
    """Simula cenários mecânicos de tendência + gap AR(1) em p.p.

    A incerteza paramétrica é incorporada por bootstrap residual: cada
    réplica gera uma pseudo-história, reestima intercepto/phi e só então
    simula o futuro. O intercepto nunca é omitido.
    """
    gap = np.asarray(gap_history_pp, dtype=float)
    gap = gap[np.isfinite(gap)]
    intercept, phi, innovations = fit_ar1(gap)
    rng = np.random.default_rng(seed)
    scenario_levels: dict[str, np.ndarray] = {
        name: np.empty((n_sim, horizon_months + 1)) for name in slopes_pp_year
    }
    scenario_gaps = np.empty((n_sim, horizon_months + 1))
    scenario_gaps[:, 0] = current_gap_pp
    for name in scenario_levels:
        scenario_levels[name][:, 0] = current_trend + current_gap_pp

    # Reestima parâmetros uma vez por réplica e reutiliza o mesmo gap futuro
    # nos cenários, isolando o efeito da inclinação da tendência.
    for i in range(n_sim):
        pseudo = np.empty(len(gap))
        pseudo[0] = gap[0]
        shocks_hist = rng.choice(innovations, size=len(gap) - 1, replace=True)
        for t in range(1, len(gap)):
            pseudo[t] = intercept + phi * pseudo[t - 1] + shocks_hist[t - 1]
        intercept_i, phi_i, _ = fit_ar1(pseudo)
        # Evita trajetórias explosivas por uma reestimação extrema isolada.
        phi_i = float(np.clip(phi_i, -0.99, 0.99))
        shocks_future = rng.choice(innovations, size=horizon_months, replace=True)
        for t in range(horizon_months):
            scenario_gaps[i, t + 1] = (
                intercept_i + phi_i * scenario_gaps[i, t] + shocks_future[t]
            )
        months = np.arange(1, horizon_months + 1)
        for name, slope in slopes_pp_year.items():
            trend = current_trend + slope * months / 12
            scenario_levels[name][i, 1:] = trend + scenario_gaps[i, 1:]

    return {
        "ar1": {
            "intercepto_pp": intercept,
            "phi": phi,
            "media_estacionaria_pp": intercept / (1 - phi) if abs(phi) < 1 else None,
            "meia_vida_meses": -math.log(2) / math.log(phi) if 0 < phi < 1 else None,
            "desvio_inovacoes_pp": float(np.std(innovations, ddof=1)),
            "n_obs_gap": int(len(gap)),
        },
        "gap_trajetorias": scenario_gaps,
        "nivel_trajetorias": scenario_levels,
    }


def summarise_trajectories(levels: np.ndarray, gaps: np.ndarray,
                           level_thresholds=(55.0, 57.5, 60.0),
                           gap_thresholds=(0.0, 0.5, 2.0, 10.0)) -> dict:
    final_level = levels[:, -1]
    final_gap = gaps[:, -1]
    return {
        "nivel_final_mediana": float(np.median(final_level)),
        "nivel_final_p05": float(np.percentile(final_level, 5)),
        "nivel_final_p95": float(np.percentile(final_level, 95)),
        "nivel_final_media": float(np.mean(final_level)),
        "gap_final_mediana_pp": float(np.median(final_gap)),
        "gap_final_p05_pp": float(np.percentile(final_gap, 5)),
        "gap_final_p95_pp": float(np.percentile(final_gap, 95)),
        "prob_nivel_final": {
            str(t): float((final_level >= t).mean()) for t in level_thresholds
        },
        "prob_nivel_algum_mes": {
            str(t): float((levels[:, 1:] >= t).any(axis=1).mean()) for t in level_thresholds
        },
        "prob_gap_final": {
            str(t): float((final_gap >= t).mean()) for t in gap_thresholds
        },
        "prob_gap_algum_mes": {
            str(t): float((gaps[:, 1:] >= t).any(axis=1).mean()) for t in gap_thresholds
        },
    }


def ensemble_mixture(scenario_levels: Mapping[str, np.ndarray],
                     scenario_gaps: np.ndarray,
                     weights: Optional[Mapping[str, float]] = None) -> dict:
    """Mistura trajetórias inteiras; não tira média de quantis."""
    names = list(scenario_levels)
    if weights is None:
        weights = {name: 1.0 for name in names}
    total = sum(weights[name] for name in names)
    weights = {name: weights[name] / total for name in names}

    # Número de trajetórias proporcional aos pesos, preservando o total da
    # primeira matriz. Com pesos iguais, cada cenário contribui igualmente.
    n_total = len(next(iter(scenario_levels.values())))
    counts = {name: int(round(weights[name] * n_total)) for name in names}
    counts[names[-1]] += n_total - sum(counts.values())
    mixed_levels = np.vstack([
        scenario_levels[name][:counts[name]] for name in names
    ])
    mixed_gaps = np.vstack([
        scenario_gaps[:counts[name]] for name in names
    ])
    summary = summarise_trajectories(mixed_levels, mixed_gaps)
    summary.update({
        "pesos_cenarios": weights,
        "trajetorias_por_cenario": counts,
        "interpretacao": (
            "Intervalo de cenários simulados sob pesos declarados; não é "
            "intervalo de confiança frequentista nem probabilidade calibrada."
        ),
    })
    return summary


# ---------------------------------------------------------------------------
# Execução principal
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def make_plots(monthly: pd.DataFrame, quarterly: pd.DataFrame, cfg: Config) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    axes[0].plot(monthly["data"], monthly["credito_pib"], label="Crédito/PIB (20622)")
    axes[0].plot(monthly["data"], monthly["mensal_tendencia_1s"],
                 label=f"Tendência HP 1s mensal (λ={cfg.monthly_lambda:,.0f})")
    axes[0].set_ylabel("% do PIB")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(monthly["data"], monthly["mensal_gap_pp_1s"], label="Gap mensal (p.p.)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(2, color="tab:red", linestyle="--", label="2 p.p.")
    axes[1].set_ylabel("p.p.")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(quarterly["data"], quarterly["trimestral_gap_pp_1s"],
                 marker="o", markersize=2, label="Gap trimestral tipo BIS (p.p.)")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].axhline(2, color="tab:red", linestyle="--", label="2 p.p.")
    axes[2].axhline(10, color="tab:purple", linestyle=":", label="10 p.p.")
    axes[2].set_ylabel("p.p.")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "gap_corrigido.png", dpi=180)
    plt.close(fig)


def run(cfg: Config, refresh_data: bool = False) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    monthly_raw, validation = load_and_validate_data(cfg, refresh=refresh_data)

    monthly = add_gap_columns(
        monthly_raw, "credito_pib", cfg.monthly_lambda, cfg.monthly_min_obs, "mensal")
    quarterly = add_gap_columns(
        quarterly_credit(monthly_raw), "credito_pib", cfg.quarterly_lambda,
        cfg.quarterly_min_obs, "trimestral")

    sensitivity = {}
    grids = {}
    for lamb in cfg.monthly_lambdas_sensitivity:
        frame = add_gap_columns(monthly_raw, "credito_pib", lamb, cfg.monthly_min_obs, "x")
        grid = threshold_grid(
            frame["data"], frame["x_gap_pp_1s"], cfg.threshold_grid_pp,
            RECESSOES_CODACE, cfg.warning_window_months, "M")
        grids[f"mensal_lambda_{int(lamb)}"] = grid
        sensitivity[str(int(lamb))] = {
            "gap_atual_pp": float(frame["x_gap_pp_1s"].iloc[-1]),
            "tendencia_atual": float(frame["x_tendencia_1s"].iloc[-1]),
            "limiar_2pp": evaluate_threshold(
                frame["data"], frame["x_gap_pp_1s"], 2.0, RECESSOES_CODACE,
                cfg.warning_window_months, "M"),
            "melhor_youden_na_grade": {
                "limiar_pp": choose_threshold(grid, "youden_periodo"),
                "youden": float(grid["youden_periodo"].max()),
            },
        }

    monthly_grid = grids[f"mensal_lambda_{int(cfg.monthly_lambda)}"]
    quarterly_grid = threshold_grid(
        quarterly["data"], quarterly["trimestral_gap_pp_1s"], cfg.threshold_grid_pp,
        RECESSOES_CODACE, cfg.warning_window_quarters, "Q")
    grids["trimestral_lambda_400000"] = quarterly_grid
    for name, grid in grids.items():
        grid.to_csv(cfg.output_dir / f"calibracao_{name}.csv", index=False)

    trend = trend_analysis(monthly_raw, cfg)
    beta = trend["principal_hac12"]["beta"]
    beta_pre2014 = trend["inclinacoes_segmentos"]["2004-2014-03"]["beta"]
    current_trend = float(monthly["mensal_tendencia_1s"].iloc[-1])
    current_gap = float(monthly["mensal_gap_pp_1s"].iloc[-1])
    horizon = (
        (pd.Timestamp(cfg.projection_end).year - pd.Timestamp(cfg.sample_end).year) * 12
        + pd.Timestamp(cfg.projection_end).month - pd.Timestamp(cfg.sample_end).month
    )
    simulation = simulate_gap_scenarios(
        monthly["mensal_gap_pp_1s"].dropna().to_numpy(),
        current_gap, current_trend,
        {
            "base_beta_2004_2019": beta,
            "quebra_beta_zero": 0.0,
            "beta_pre_2014": beta_pre2014,
        },
        horizon, cfg.n_simulations, cfg.seed,
    )
    scenarios = {
        name: summarise_trajectories(levels, simulation["gap_trajetorias"])
        for name, levels in simulation["nivel_trajetorias"].items()
    }
    ensemble = ensemble_mixture(
        simulation["nivel_trajetorias"], simulation["gap_trajetorias"])

    monthly.to_csv(cfg.output_dir / "serie_mensal_gap_corrigido.csv", index=False)
    quarterly.to_csv(cfg.output_dir / "serie_trimestral_gap_corrigido.csv", index=False)
    make_plots(monthly, quarterly, cfg)

    result = {
        "versao": __version__,
        "config": _jsonable(asdict(cfg)),
        "validacao_dados": validation,
        "estado_atual": {
            "data": monthly["data"].max().date().isoformat(),
            "credito_pib_percent": float(monthly["credito_pib"].iloc[-1]),
            "tendencia_hp_mensal_1s": current_trend,
            "gap_mensal_pp_1s": current_gap,
            "gap_mensal_relativo_percent_1s": float(
                monthly["mensal_gap_relativo_percent_1s"].iloc[-1]),
            "gap_trimestral_pp_1s": float(quarterly["trimestral_gap_pp_1s"].iloc[-1]),
            "data_trimestral": quarterly["data"].max().date().isoformat(),
        },
        "sensibilidade_lambda_mensal": sensitivity,
        "mensal_principal": {
            "lambda": cfg.monthly_lambda,
            "limiar_2pp": evaluate_threshold(
                monthly["data"], monthly["mensal_gap_pp_1s"], 2.0,
                RECESSOES_CODACE, cfg.warning_window_months, "M"),
            "melhor_youden_na_grade": {
                "limiar_pp": choose_threshold(monthly_grid, "youden_periodo"),
                "youden": float(monthly_grid["youden_periodo"].max()),
            },
            "leave_one_recession_out": leave_one_recession_out(
                monthly["data"], monthly["mensal_gap_pp_1s"], cfg.threshold_grid_pp,
                RECESSOES_CODACE, cfg.warning_window_months, "M"),
            "validacao_cronologica": chronological_validation(
                monthly["data"], monthly["mensal_gap_pp_1s"], cfg.threshold_grid_pp,
                RECESSOES_CODACE, cfg.warning_window_months, "M"),
        },
        "trimestral_tipo_bis": {
            "lambda": cfg.quarterly_lambda,
            "limiar_2pp": evaluate_threshold(
                quarterly["data"], quarterly["trimestral_gap_pp_1s"], 2.0,
                RECESSOES_CODACE, cfg.warning_window_quarters, "Q"),
            "limiar_10pp": evaluate_threshold(
                quarterly["data"], quarterly["trimestral_gap_pp_1s"], 10.0,
                RECESSOES_CODACE, cfg.warning_window_quarters, "Q"),
            "melhor_youden_na_grade": {
                "limiar_pp": choose_threshold(quarterly_grid, "youden_periodo"),
                "youden": float(quarterly_grid["youden_periodo"].max()),
            },
            "leave_one_recession_out": leave_one_recession_out(
                quarterly["data"], quarterly["trimestral_gap_pp_1s"], cfg.threshold_grid_pp,
                RECESSOES_CODACE, cfg.warning_window_quarters, "Q"),
            "validacao_cronologica": chronological_validation(
                quarterly["data"], quarterly["trimestral_gap_pp_1s"], cfg.threshold_grid_pp,
                RECESSOES_CODACE, cfg.warning_window_quarters, "Q"),
        },
        "tendencia_linear": trend,
        "projecao": {
            "horizonte_meses": horizon,
            "data_final": cfg.projection_end,
            "ar1_gap": simulation["ar1"],
            "cenarios": scenarios,
            "ensemble_mistura_igual": ensemble,
        },
        "avisos_metodologicos": [
            "Recall dentro da amostra não é prova de capacidade preditiva.",
            "Janelas incompletas por burn-in do HP são excluídas do recall principal.",
            "O ensemble é uma mistura de cenários mecânicos com pesos iguais declarados.",
            "Extensões redesenhadas ficam em extensoes.py; o núcleo não as trata como prova.",
        ],
    }
    result = _jsonable(result)
    (cfg.output_dir / "results_corrigido.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MESEC-BR núcleo corrigido")
    parser.add_argument("--refresh-data", action="store_true",
                        help="baixa novamente as séries do SGS")
    parser.add_argument("--sample-end", default=Config.sample_end)
    parser.add_argument("--simulations", type=int, default=Config.n_simulations)
    parser.add_argument("--extensions", action="store_true",
                        help="executa também as extensões redesenhadas")
    args = parser.parse_args()
    cfg = Config(sample_end=args.sample_end, n_simulations=args.simulations)
    result = run(cfg, refresh_data=args.refresh_data)
    state = result["estado_atual"]
    ensemble = result["projecao"]["ensemble_mistura_igual"]
    print(f"Crédito/PIB {state['data']}: {state['credito_pib_percent']:.2f}%")
    print(f"Gap mensal corrigido: {state['gap_mensal_pp_1s']:+.2f} p.p.")
    print(f"Gap trimestral tipo BIS: {state['gap_trimestral_pp_1s']:+.2f} p.p.")
    print(
        "Ensemble dez/2027: "
        f"{ensemble['nivel_final_mediana']:.2f}% "
        f"[{ensemble['nivel_final_p05']:.2f}%, {ensemble['nivel_final_p95']:.2f}%]"
    )
    print(f"Resultados: {cfg.output_dir / 'results_corrigido.json'}")
    if args.extensions:
        from extensoes import run_extensions
        run_extensions(cfg, refresh=args.refresh_data)
        print(f"Extensões: {cfg.output_dir / 'results_extensoes.json'}")


if __name__ == "__main__":
    main()
