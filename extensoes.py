"""Extensões redesenhadas do MESEC-BR.

Princípios:
* nenhuma extensão é chamada de prova ou robustez confirmatória;
* séries e códigos SGS são explícitos e cacheados com hash;
* CCF usa pré-branqueamento, não correlação de níveis persistentes;
* dinâmica principal é projeção local com HAC e VAR em transformações
  estacionárias;
* Johansen/VECM só é estimado se passar por um gate de integração;
* M0-M3 prevê variação futura em 12 meses, com VIF, HAC e validação temporal;
* Logit é Firth, pré-especificado, sem pesos arbitrários, sem busca de
  especificação e com embargo temporal.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen, select_order

from mesec_br import (
    Config,
    RECESSOES_CODACE,
    _jsonable,
    add_gap_columns,
    fetch_sgs_series,
    load_and_validate_data,
)

SERIES_EXTENSOES: dict[str, tuple[int, str, str]] = {
    # nome: código, início solicitado, descrição
    "inad_total": (21082, "2011-03-01", "Inadimplência >90 dias, total (%)"),
    "inad_pj": (21083, "2011-03-01", "Inadimplência >90 dias, PJ total (%)"),
    "inad_pf": (21084, "2011-03-01", "Inadimplência >90 dias, PF total (%)"),
    "selic_efetiva": (4189, "2011-01-01", "Selic efetiva média mensal anualizada (% a.a.)"),
    "ipca_12m": (13522, "2011-01-01", "IPCA acumulado em 12 meses (%)"),
    "desemprego": (24369, "2012-03-01", "Taxa de desocupação PNAD Contínua, trimestre móvel (%)"),
    "comprometimento_renda": (29034, "2011-01-01", "Comprometimento de renda das famílias (%)"),
    "endividamento_familias": (29037, "2011-01-01", "Endividamento das famílias/renda 12m (%)"),
    "endividamento_sem_habitacional": (29038, "2011-01-01", "Endividamento sem crédito habitacional/renda 12m (%)"),
}


def load_extension_data(cfg: Config, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    credit, validation = load_and_validate_data(cfg, refresh=refresh)
    monthly = add_gap_columns(
        credit, "credito_pib", cfg.monthly_lambda, cfg.monthly_min_obs, "mensal")
    df = monthly[["data", "credito_pib", "mensal_tendencia_1s", "mensal_gap_pp_1s"]].rename(
        columns={
            "mensal_tendencia_1s": "tendencia_hp_pp",
            "mensal_gap_pp_1s": "gap_pp",
        }
    )
    metadata = {"credito": validation["series"], "extensoes": {}}
    for name, (code, start, description) in SERIES_EXTENSOES.items():
        series, meta = fetch_sgs_series(code, start, cfg.sample_end, cfg.data_dir, refresh)
        meta = dict(meta)
        meta["descricao"] = description
        metadata["extensoes"][name] = meta
        df = df.merge(
            series.rename(columns={"valor": name}), on="data", how="left")

    df = df.sort_values("data").reset_index(drop=True)
    df["selic_real"] = ((1 + df["selic_efetiva"] / 100) /
                        (1 + df["ipca_12m"] / 100) - 1) * 100
    df["d_credito_1m"] = df["credito_pib"].diff()
    df["d_credito_12m"] = df["credito_pib"].diff(12)
    df["d_inad_total"] = df["inad_total"].diff()
    df["d_inad_pj"] = df["inad_pj"].diff()
    df["d_inad_pf"] = df["inad_pf"].diff()
    df["d_desemprego"] = df["desemprego"].diff()
    df["d_desemprego_12m"] = df["desemprego"].diff(12)
    df["d_endividamento_12m"] = df["endividamento_familias"].diff(12)
    return df, metadata


# ---------------------------------------------------------------------------
# Estacionariedade
# ---------------------------------------------------------------------------

def _adf_p(y: np.ndarray, regression: str = "c") -> float:
    return float(adfuller(y, regression=regression, autolag="AIC", result_object=False)[1])


def _kpss_p(y: np.ndarray, regression: str = "c") -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kpss(y, regression=regression, nlags="auto", result_object=False)[1])


def stationarity_screen(df: pd.DataFrame, columns: Sequence[str]) -> dict:
    output = {}
    for col in columns:
        y = df[col].dropna().to_numpy(dtype=float)
        dy = np.diff(y)
        item = {
            "n_obs": int(len(y)),
            "inicio": df.loc[df[col].notna(), "data"].min().date().isoformat(),
            "fim": df.loc[df[col].notna(), "data"].max().date().isoformat(),
            "adf_nivel_p": _adf_p(y, "ct" if col in {"credito_pib", "endividamento_familias"} else "c"),
            "kpss_nivel_p": _kpss_p(y, "ct" if col in {"credito_pib", "endividamento_familias"} else "c"),
            "adf_diferenca_p": _adf_p(dy, "c"),
            "kpss_diferenca_p": _kpss_p(dy, "c"),
        }
        item["compativel_I1"] = bool(
            item["adf_nivel_p"] > 0.05 and item["kpss_nivel_p"] < 0.05
            and item["adf_diferenca_p"] < 0.05 and item["kpss_diferenca_p"] > 0.05
        )
        item["compativel_I0"] = bool(
            item["adf_nivel_p"] < 0.05 and item["kpss_nivel_p"] > 0.05
        )
        output[col] = item
    return output


# ---------------------------------------------------------------------------
# CCF pré-branqueada e projeções locais
# ---------------------------------------------------------------------------

def _ar_design(y: np.ndarray, lags: int, start: int) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    target = []
    for t in range(start, len(y)):
        rows.append([1.0] + [y[t - lag] for lag in range(1, lags + 1)])
        target.append(y[t])
    return np.asarray(rows), np.asarray(target)


def prewhitened_ccf(x: Sequence[float], y: Sequence[float], max_lag: int = 24,
                    max_ar: int = 12) -> dict:
    """CCF após aplicar o filtro AR de x também a y.

    Lag positivo k significa corr(x_t, y_{t+k}): x antecede y.
    """
    frame = pd.DataFrame({"x": x, "y": y}).dropna().reset_index(drop=True)
    xv = frame["x"].to_numpy(dtype=float)
    yv = frame["y"].to_numpy(dtype=float)
    start = max_ar
    best = None
    for lags in range(0, max_ar + 1):
        X, target = _ar_design(xv, lags, start)
        coef = np.linalg.lstsq(X, target, rcond=None)[0]
        resid = target - X @ coef
        sigma2 = max(float(resid @ resid / len(resid)), 1e-12)
        aic = len(resid) * math.log(sigma2) + 2 * (lags + 1)
        if best is None or aic < best[0]:
            best = (aic, lags, coef)
    _, ar_lags, coef = best
    Xx, target_x = _ar_design(xv, ar_lags, start)
    Xy, target_y = _ar_design(yv, ar_lags, start)
    x_resid = target_x - Xx @ coef
    y_resid = target_y - Xy @ coef

    correlations = []
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = x_resid[:len(x_resid) - lag or None], y_resid[lag:]
        else:
            a, b = x_resid[-lag:], y_resid[:len(y_resid) + lag]
        corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 else np.nan
        correlations.append({
            "lag_meses": lag,
            "correlacao": corr,
            "n_pares": int(len(a)),
            "banda_aprox_95": float(1.96 / math.sqrt(len(a))) if len(a) else np.nan,
        })
    peak = max(correlations, key=lambda z: abs(z["correlacao"]))
    return {
        "ar_lags_x": int(ar_lags),
        "n_obs": int(len(frame)),
        "interpretacao_lag": "lag positivo: x antecede y",
        "pico_absoluto": peak,
        "correlacoes": correlations,
        "aviso": "Banda aproximada; múltiplos lags exigem cautela contra seleção do pico.",
    }


def local_projections(df: pd.DataFrame, horizons=(3, 6, 9, 12, 18, 24)) -> list[dict]:
    """Associação dinâmica gap_t -> variação futura da inadimplência."""
    data = df.copy()
    controls = ["inad_total", "selic_real", "d_desemprego_12m"]
    output = []
    for h in horizons:
        data["alvo"] = data["inad_total"].shift(-h) - data["inad_total"]
        sample = data[["data", "alvo", "gap_pp"] + controls].dropna()
        X = sm.add_constant(sample[["gap_pp"] + controls].astype(float))
        model = sm.OLS(sample["alvo"].astype(float), X).fit(
            cov_type="HAC", cov_kwds={"maxlags": h + 12})
        output.append({
            "horizonte_meses": int(h),
            "n_obs": int(len(sample)),
            "inicio": sample["data"].min().date().isoformat(),
            "fim_origem": sample["data"].max().date().isoformat(),
            "coef_gap_pp": float(model.params["gap_pp"]),
            "erro_padrao_hac": float(model.bse["gap_pp"]),
            "ic95": [float(model.conf_int().loc["gap_pp", 0]),
                     float(model.conf_int().loc["gap_pp", 1])],
            "p_valor_hac": float(model.pvalues["gap_pp"]),
            "r2": float(model.rsquared),
        })
    return output


# ---------------------------------------------------------------------------
# VAR estacionário, Granger e gate Johansen/VECM
# ---------------------------------------------------------------------------

def stationary_var(df: pd.DataFrame) -> dict:
    columns = ["d_credito_1m", "d_inad_total", "selic_real", "d_desemprego"]
    sample = df[["data"] + columns].dropna().reset_index(drop=True)
    values = sample[columns].astype(float)
    selection = VAR(values).select_order(maxlags=12)
    lag_bic = int(selection.selected_orders["bic"])
    lag_aic = int(selection.selected_orders["aic"])
    # BIC deixa autocorrelação residual forte; escolhe o menor lag até 12
    # cujos resíduos passam no Ljung-Box(12) em todas as equações.
    lag = max(1, lag_aic)
    for candidate in range(1, 13):
        candidate_model = VAR(values).fit(candidate)
        pvals = []
        for j in range(len(columns)):
            lb = acorr_ljungbox(
                np.asarray(candidate_model.resid)[:, j], lags=[12], return_df=True)
            pvals.append(float(lb["lb_pvalue"].iloc[0]))
        if min(pvals) > 0.05:
            lag = candidate
            break
    model = VAR(values).fit(lag)
    model_aic = VAR(values).fit(max(1, lag_aic))
    roots = np.abs(model.roots)
    granger = {}
    pairs = [
        ("gap_credito_para_inad", "d_inad_total", ["d_credito_1m"]),
        ("inad_para_credito", "d_credito_1m", ["d_inad_total"]),
        ("selic_para_credito", "d_credito_1m", ["selic_real"]),
        ("selic_para_inad", "d_inad_total", ["selic_real"]),
        ("desemprego_para_inad", "d_inad_total", ["d_desemprego"]),
    ]
    for label, caused, causing in pairs:
        test = model.test_causality(caused, causing, kind="f")
        granger[label] = {
            "estatistica_f": float(test.test_statistic),
            "p_valor": float(test.pvalue),
        }
    resid_lb = {}
    resid_lb_aic = {}
    for j, col in enumerate(columns):
        lb = acorr_ljungbox(np.asarray(model.resid)[:, j], lags=[12], return_df=True)
        resid_lb[col] = float(lb["lb_pvalue"].iloc[0])
        lb_aic = acorr_ljungbox(np.asarray(model_aic.resid)[:, j], lags=[12], return_df=True)
        resid_lb_aic[col] = float(lb_aic["lb_pvalue"].iloc[0])
    granger_aic = {}
    for label, caused, causing in pairs:
        test = model_aic.test_causality(caused, causing, kind="f")
        granger_aic[label] = {
            "estatistica_f": float(test.test_statistic),
            "p_valor": float(test.pvalue),
        }
    return {
        "variaveis": columns,
        "inicio": sample["data"].min().date().isoformat(),
        "fim": sample["data"].max().date().isoformat(),
        "n_obs": int(len(sample)),
        "lag_aic": lag_aic,
        "lag_bic": lag_bic,
        "lag_usado": lag,
        "estavel_raizes_fora_circulo_unitario": bool(np.all(roots > 1)),
        "menor_modulo_raiz_inversa": float(roots.min()),
        "granger_lag_diagnostico": granger,
        "granger_aic_sensibilidade": granger_aic,
        "ljung_box_residuos_12_p_lag_diagnostico": resid_lb,
        "ljung_box_residuos_12_p_aic": resid_lb_aic,
        "aviso": "Granger é precedência preditiva, não causalidade estrutural.",
    }


def johansen_vecm_gate(df: pd.DataFrame, stationarity: Mapping[str, dict]) -> dict:
    pairs = [
        ("credito_inad_total", "credito_pib", "inad_total"),
        ("credito_inad_pj", "credito_pib", "inad_pj"),
        ("credito_inad_pf", "credito_pib", "inad_pf"),
    ]
    output = {}
    for label, left, right in pairs:
        gate = bool(stationarity[left]["compativel_I1"]
                    and stationarity[right]["compativel_I1"])
        item = {
            "variaveis": [left, right],
            "gate_I1_aprovado": gate,
            "estimado": False,
        }
        if not gate:
            item["motivo"] = (
                "Ao menos uma série não passou simultaneamente nos critérios "
                "ADF/KPSS de nível e diferença; VECM não forçado."
            )
            output[label] = item
            continue

        sample = df[["data", left, right]].dropna().reset_index(drop=True)
        values = sample[[left, right]].astype(float).to_numpy()
        order = select_order(values, maxlags=12, deterministic="ci")
        lag = max(1, int(order.bic))
        joh = coint_johansen(values, det_order=0, k_ar_diff=lag)
        trace = [float(v) for v in joh.trace_stat]
        trace_cv95 = [float(v) for v in joh.cvt[:, 1]]
        maxeig = [float(v) for v in joh.max_eig_stat]
        maxeig_cv95 = [float(v) for v in joh.cvm[:, 1]]
        rank_trace = int(sum(trace[i] > trace_cv95[i] for i in range(len(trace))))
        # Posto sequencial: para no primeiro não-rejeitado.
        rank = 0
        for i in range(len(trace)):
            if trace[i] > trace_cv95[i]:
                rank = i + 1
            else:
                break
        item.update({
            "inicio": sample["data"].min().date().isoformat(),
            "fim": sample["data"].max().date().isoformat(),
            "n_obs": int(len(sample)),
            "lag_diferencas_bic": lag,
            "trace": trace,
            "trace_cv95": trace_cv95,
            "max_eigen": maxeig,
            "max_eigen_cv95": maxeig_cv95,
            "posto_trace_sequencial": rank,
            "posto_trace_contagem_bruta": rank_trace,
        })
        if rank == 1:
            fitted = VECM(values, k_ar_diff=lag, coint_rank=1,
                          deterministic="ci").fit()
            alpha = np.asarray(fitted.alpha).ravel()
            beta = np.asarray(fitted.beta).ravel()
            if beta[0] != 0:
                beta_norm = beta / beta[0]
                alpha_norm = alpha * beta[0]
            else:
                beta_norm, alpha_norm = beta, alpha
            persistence = 1 + float(beta_norm @ alpha_norm)
            half_life = (
                -math.log(2) / math.log(abs(persistence))
                if 0 < abs(persistence) < 1 else None
            )
            item.update({
                "estimado": True,
                "alpha_normalizado": [float(v) for v in alpha_norm],
                "beta_normalizado": [float(v) for v in beta_norm],
                "persistencia_ect_aprox": persistence,
                "meia_vida_ect_meses": half_life,
            })
        else:
            item["motivo"] = "Posto diferente de 1; VECM bivariado não estimado."
        output[label] = item
    return output


# ---------------------------------------------------------------------------
# M0-M3 preditivos em diferenças
# ---------------------------------------------------------------------------

MODELOS_M: dict[str, list[str]] = {
    "M0": ["gap_pp", "d_credito_12m"],
    "M1": ["gap_pp", "d_credito_12m", "selic_real"],
    "M2": ["gap_pp", "d_credito_12m", "selic_real", "ipca_12m"],
    "M3": [
        "gap_pp", "d_credito_12m", "selic_real", "ipca_12m",
        "d_desemprego_12m", "inad_total", "d_endividamento_12m",
    ],
}


def _vif_table(X: pd.DataFrame) -> dict[str, float]:
    values = sm.add_constant(X.astype(float), has_constant="add")
    output = {}
    for i, col in enumerate(values.columns):
        if col != "const":
            output[col] = float(variance_inflation_factor(values.to_numpy(), i))
    return output


def predictive_models(df: pd.DataFrame, horizon: int = 12,
                      min_train: int = 60) -> dict:
    data = df.copy()
    data["alvo_d_credito_futuro"] = (
        data["credito_pib"].shift(-horizon) - data["credito_pib"])
    output = {}
    todas_variaveis = sorted({v for features in MODELOS_M.values() for v in features})
    base_comum = data[["data", "alvo_d_credito_futuro"] + todas_variaveis].dropna().reset_index(drop=True)
    for name, features in MODELOS_M.items():
        sample = base_comum.copy()
        X = sm.add_constant(sample[features].astype(float), has_constant="add")
        y = sample["alvo_d_credito_futuro"].astype(float)
        fitted = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon + 6})

        predictions = []
        actual = []
        naive = []
        dates = []
        # Origem t: treino só usa origens <= t-horizon, cujo alvo já terminou.
        for t in range(min_train + horizon, len(sample)):
            train_end = t - horizon
            X_train = X.iloc[:train_end + 1]
            y_train = y.iloc[:train_end + 1]
            coef = np.linalg.lstsq(X_train.to_numpy(), y_train.to_numpy(), rcond=None)[0]
            predictions.append(float(X.iloc[t].to_numpy() @ coef))
            actual.append(float(y.iloc[t]))
            naive.append(0.0)
            dates.append(sample.loc[t, "data"])
        pred = np.asarray(predictions)
        act = np.asarray(actual)
        output[name] = {
            "variaveis": features,
            "alvo": f"credito_pib(t+{horizon}) - credito_pib(t), p.p.",
            "n_obs": int(len(sample)),
            "inicio": sample["data"].min().date().isoformat(),
            "fim_origem": sample["data"].max().date().isoformat(),
            "coeficientes": {k: float(v) for k, v in fitted.params.items()},
            "erros_padrao_hac": {k: float(v) for k, v in fitted.bse.items()},
            "p_valores_hac": {k: float(v) for k, v in fitted.pvalues.items()},
            "r2_amostra_completa": float(fitted.rsquared),
            "vif": _vif_table(sample[features]),
            "validacao_temporal": {
                "embargo_meses": horizon,
                "n_previsoes": int(len(act)),
                "inicio": dates[0].date().isoformat() if dates else None,
                "fim": dates[-1].date().isoformat() if dates else None,
                "rmse": float(np.sqrt(np.mean((act - pred) ** 2))),
                "mae": float(np.mean(np.abs(act - pred))),
                "rmse_ingenuo_zero": float(np.sqrt(np.mean(act ** 2))),
                "mae_ingenuo_zero": float(np.mean(np.abs(act))),
                "correlacao_previsao_realizado": float(np.corrcoef(pred, act)[0, 1]),
            },
        }
    return output


# ---------------------------------------------------------------------------
# Logit Firth pré-especificado
# ---------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def fit_firth_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 100,
                    ridge: float = 1.0) -> dict:
    """Logit Firth + prior fraco N(0,1) nos coeficientes; X inclui intercepto."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    for iteration in range(max_iter):
        p = _sigmoid(X @ beta)
        w = np.clip(p * (1 - p), 1e-10, None)
        info = X.T @ (X * w[:, None])
        info_inv = np.linalg.pinv(info)
        # Diagonal da matriz chapéu ponderada.
        hat = w * np.einsum("ij,jk,ik->i", X, info_inv, X)
        penalty = np.diag([0.0] + [ridge] * (X.shape[1] - 1))
        score = X.T @ (y - p + hat * (0.5 - p)) - penalty @ beta
        step = np.linalg.pinv(info + penalty) @ score
        beta_new = beta + step
        if np.max(np.abs(step)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    p = _sigmoid(X @ beta)
    w = np.clip(p * (1 - p), 1e-10, None)
    info = X.T @ (X * w[:, None])
    cov = np.linalg.pinv(info + np.diag([0.0] + [ridge] * (X.shape[1] - 1)))
    return {
        "beta": beta,
        "se": np.sqrt(np.maximum(np.diag(cov), 0)),
        "probabilidades": p,
        "iteracoes": iteration + 1,
    }


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    p = np.asarray(p)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def _binary_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    base = np.full_like(p, y.mean())
    return {
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "negativos": int(len(y) - y.sum()),
        "taxa_base": float(y.mean()),
        "auc": _auc(y, p),
        "brier": float(np.mean((y - p) ** 2)),
        "brier_taxa_base": float(np.mean((y - base) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def recession_logit(df: pd.DataFrame, horizon: int = 12,
                    min_train: int = 48) -> dict:
    features = ["gap_pp", "selic_real", "d_desemprego_12m", "inad_total"]
    data = df.copy()
    data["recessao"] = 0
    for start, end in RECESSOES_CODACE.values():
        data.loc[(data["data"] >= start) & (data["data"] <= end), "recessao"] = 1
    data["alvo"] = data["recessao"].shift(-horizon)
    sample = data[["data", "alvo", "recessao"] + features].dropna().reset_index(drop=True)

    def design(train: pd.DataFrame, frame: pd.DataFrame):
        means = train[features].mean()
        scales = train[features].std(ddof=0).replace(0, 1)
        X_train = np.column_stack([
            np.ones(len(train)), ((train[features] - means) / scales).to_numpy()])
        X_frame = np.column_stack([
            np.ones(len(frame)), ((frame[features] - means) / scales).to_numpy()])
        return X_train, X_frame, means, scales

    X_all, _, means, scales = design(sample, sample)
    full = fit_firth_logit(X_all, sample["alvo"].to_numpy())
    names = ["intercepto"] + features

    # Walk-forward expansivo com embargo igual ao horizonte.
    wf_rows = []
    for t in range(min_train + horizon, len(sample)):
        train = sample.iloc[:t - horizon + 1]
        if train["alvo"].nunique() < 2:
            continue
        X_train, X_test, _, _ = design(train, sample.iloc[[t]])
        fitted = fit_firth_logit(X_train, train["alvo"].to_numpy())
        prob = float(_sigmoid(X_test @ fitted["beta"])[0])
        wf_rows.append({
            "data_origem": sample.loc[t, "data"],
            "alvo": int(sample.loc[t, "alvo"]),
            "probabilidade": prob,
        })
    wf = pd.DataFrame(wf_rows)

    # Leave-one-recession-out: remove janela prévia, recessão e embargo.
    loro = []
    for name, (start, end) in RECESSOES_CODACE.items():
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        test_mask = (
            (sample["data"] + pd.DateOffset(months=horizon) >= start_ts)
            & (sample["data"] + pd.DateOffset(months=horizon) <= end_ts)
        )
        if test_mask.sum() == 0:
            continue
        exclude = (
            (sample["data"] >= start_ts - pd.DateOffset(months=2 * horizon))
            & (sample["data"] <= end_ts)
        )
        train = sample[~exclude]
        test = sample[test_mask]
        if train["alvo"].nunique() < 2:
            loro.append({"recessao": name, "estimavel": False})
            continue
        X_train, X_test, _, _ = design(train, test)
        fitted = fit_firth_logit(X_train, train["alvo"].to_numpy())
        probs = _sigmoid(X_test @ fitted["beta"])
        loro.append({
            "recessao": name,
            "estimavel": True,
            "n_origens_teste": int(len(test)),
            "probabilidade_media": float(np.mean(probs)),
            "probabilidade_maxima": float(np.max(probs)),
        })

    return {
        "especificacao_pre_especificada": features,
        "alvo": f"recessão Codace em t+{horizon} meses",
        "sem_pesos_de_classe": True,
        "sem_gap_ao_quadrado": True,
        "sem_busca_de_especificacao": True,
        "n_obs": int(len(sample)),
        "inicio": sample["data"].min().date().isoformat(),
        "fim_origem": sample["data"].max().date().isoformat(),
        "positivos_amostra_completa": int(sample["alvo"].sum()),
        "coeficientes_padronizados": {
            name: float(value) for name, value in zip(names, full["beta"])
        },
        "erros_padrao_aprox": {
            name: float(value) for name, value in zip(names, full["se"])
        },
        "metricas_amostra_completa": _binary_metrics(
            sample["alvo"].to_numpy(), full["probabilidades"]),
        "walk_forward": {
            "embargo_meses": horizon,
            "inicio": wf["data_origem"].min().date().isoformat() if len(wf) else None,
            "fim": wf["data_origem"].max().date().isoformat() if len(wf) else None,
            **(_binary_metrics(wf["alvo"].to_numpy(), wf["probabilidade"].to_numpy())
               if len(wf) else {}),
        },
        "leave_one_recession_out": loro,
        "_walk_forward_frame": wf,
        "aviso": (
            "Meses positivos são sobrepostos e pertencem a poucos episódios; "
            "AUC mensal não equivale a validação por recessões independentes."
        ),
    }


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def make_extension_plots(df: pd.DataFrame, ccf: dict, projections: list[dict],
                         logit: dict, cfg: Config) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    corr = pd.DataFrame(ccf["correlacoes"])
    axes[0].bar(corr["lag_meses"], corr["correlacao"], width=0.8)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("CCF pré-branqueada: gap -> inadimplência total")
    axes[0].set_xlabel("Lag em meses (positivo: gap antecede inadimplência)")
    axes[0].set_ylabel("Correlação")
    axes[0].grid(alpha=0.25)

    proj = pd.DataFrame(projections)
    axes[1].errorbar(
        proj["horizonte_meses"], proj["coef_gap_pp"],
        yerr=[proj["coef_gap_pp"] - proj["ic95"].str[0],
              proj["ic95"].str[1] - proj["coef_gap_pp"]],
        marker="o", capsize=3)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Projeção local: gap e variação futura da inadimplência")
    axes[1].set_xlabel("Horizonte em meses")
    axes[1].set_ylabel("p.p. de inadimplência por 1 p.p. de gap")
    axes[1].grid(alpha=0.25)

    wf = logit.get("_walk_forward_frame")
    if wf is not None and len(wf):
        axes[2].plot(wf["data_origem"], wf["probabilidade"], label="Probabilidade walk-forward")
        axes[2].scatter(wf.loc[wf["alvo"] == 1, "data_origem"],
                        wf.loc[wf["alvo"] == 1, "probabilidade"],
                        color="tab:red", s=18, label="Recessão em t+12")
    axes[2].set_title("Logit Firth pré-especificado")
    axes[2].set_ylabel("Probabilidade")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "extensoes_redesenhadas.png", dpi=180)
    plt.close(fig)


def run_extensions(cfg: Config, refresh: bool = False) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    df, metadata = load_extension_data(cfg, refresh=refresh)
    df.to_csv(cfg.output_dir / "base_extensoes.csv", index=False)

    stationarity = stationarity_screen(df, [
        "credito_pib", "gap_pp", "inad_total", "inad_pj", "inad_pf",
        "selic_real", "ipca_12m", "desemprego", "endividamento_familias",
    ])
    ccf_total = prewhitened_ccf(df["gap_pp"], df["inad_total"])
    ccf_pj = prewhitened_ccf(df["gap_pp"], df["inad_pj"])
    ccf_pf = prewhitened_ccf(df["gap_pp"], df["inad_pf"])
    projections = local_projections(df)
    var_result = stationary_var(df)
    vecm_result = johansen_vecm_gate(df, stationarity)
    models = predictive_models(df)
    logit = recession_logit(df)
    make_extension_plots(df, ccf_total, projections, logit, cfg)

    result = {
        "versao": "11.0.0-extensoes",
        "amostra_ate": cfg.sample_end,
        "series": metadata,
        "estado_atual": {
            "data": df["data"].max().date().isoformat(),
            **{
                col: float(df[col].dropna().iloc[-1])
                for col in [
                    "credito_pib", "gap_pp", "inad_total", "inad_pj", "inad_pf",
                    "selic_efetiva", "ipca_12m", "selic_real", "desemprego",
                    "comprometimento_renda", "endividamento_familias",
                ]
            },
        },
        "estacionariedade": stationarity,
        "ccf_pre_branqueada": {
            "gap_para_inad_total": ccf_total,
            "gap_para_inad_pj": ccf_pj,
            "gap_para_inad_pf": ccf_pf,
        },
        "projecoes_locais": projections,
        "var_estacionario": var_result,
        "johansen_vecm_gate": vecm_result,
        "modelos_preditivos_m0_m3": models,
        "logit_firth": logit,
        "interpretacao": [
            "Extensões são associações dinâmicas e exercícios preditivos, não identificação causal.",
            "VECM só aparece se o gate de integração e o posto sustentarem a estimação.",
            "Logit usa poucos episódios recessivos; métricas mensais têm dependência forte.",
        ],
    }
    result = _jsonable(result)
    (cfg.output_dir / "results_extensoes.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Extensões redesenhadas do MESEC-BR")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--sample-end", default=Config.sample_end)
    args = parser.parse_args()
    cfg = Config(sample_end=args.sample_end)
    result = run_extensions(cfg, refresh=args.refresh_data)
    print("Extensões redesenhadas executadas.")
    print(f"Resultados: {cfg.output_dir / 'results_extensoes.json'}")
    print(f"Figura: {cfg.output_dir / 'extensoes_redesenhadas.png'}")


if __name__ == "__main__":
    main()
