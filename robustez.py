"""Análises de robustez do MESEC-BR corrigido.

Este módulo é deliberadamente separado do núcleo (``mesec_br.py``). Ele usa
somente os CSVs já cacheados em ``data/`` (nunca baixa dados: se o cache não
existir, falha) e as funções existentes do núcleo.

Desenho e limites (declarados antes dos resultados):

1. Eventos completos: especificações principais mensal (lambda=129600,
   burn-in=60, janela=24 meses) e trimestral tipo BIS (lambda=400000,
   burn-in=20, janela=8 trimestres), limiar fixo de 2 p.p. Só entram eventos
   cuja janela pré-recessão está integralmente observada.
2. Sensibilidade: janela de antecipação, burn-in e lambda variam, mas o
   limiar fica fixo em 2 p.p. para não selecionar o limiar nos mesmos dados
   usados para avaliar. Como a tendência one-sided em ``t`` não depende do
   burn-in (ele só mascara o início), reaproveitamos a mesma série.
3. Custo-perda: exercício de decisão sobre a grade de limiares, com custos
   por período (FN:FP). Não é validação fora da amostra: o limiar "ótimo"
   é escolhido e avaliado na mesma amostra histórica.
4. Revisões: gap one-sided (tempo real) contra gap two-sided calculado com
   a amostra completa até ago/2026. É uma comparação contra a vintage
   final, não uma reconstrução de vintages históricas sucessivas.
5. Projeção pseudo-fora-da-amostra: em cada origem mensal, inclinação da
   tendência (OLS expansiva desde jan/2004) e AR(1) do gap são reestimados
   somente com dados até a origem. O gap realizado no alvo é o gap
   one-sided daquela data. Origens mensais geram erros sobrepostos nos
   horizontes longos; por isso também reportamos a subamostra de origens
   espaçadas pelo horizonte. Intervalos do AR(1) são analíticos e ignoram
   incerteza de parâmetros e da tendência: cobertura é condicional.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mesec_br import (
    RECESSOES_CODACE,
    Config,
    add_gap_columns,
    evaluate_threshold,
    fit_ar1,
    load_and_validate_data,
    quarterly_credit,
    threshold_grid,
)

BASE_DIR = Path(__file__).resolve().parent
LIMIAR_PP = 2.0
RAZOES_CUSTO = (1.0, 2.0, 5.0, 10.0)
HORIZONTES_MESES = (6, 12, 16)


# ---------------------------------------------------------------------------
# Carga (somente cache)
# ---------------------------------------------------------------------------

def load_cached(cfg: Config | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Config]:
    """Carrega mensal/trimestral apenas do cache; falha se ele não existir."""
    cfg = cfg or Config(data_dir=BASE_DIR / "data", output_dir=BASE_DIR / "output")
    for code in (20622, 20539, 4382):
        if not (cfg.data_dir / f"sgs_{code}.csv").exists():
            raise FileNotFoundError(
                f"Cache ausente: {cfg.data_dir / f'sgs_{code}.csv'}. "
                "robustez.py não baixa dados; rode o núcleo antes."
            )
    monthly, _ = load_and_validate_data(cfg, refresh=False)
    quarterly = quarterly_credit(monthly)
    return monthly, quarterly, cfg


def _mask_burn_in(gap: np.ndarray, burn_in: int) -> np.ndarray:
    """Mascara os primeiros ``burn_in - 1`` valores (mesma tendência 1s)."""
    out = np.asarray(gap, dtype=float).copy()
    out[: burn_in - 1] = np.nan
    return out


def _gap_series(df: pd.DataFrame, lamb: float, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    out = add_gap_columns(df, "credito_pib", lamb, min_obs, "rob")
    return out["rob_gap_pp_1s"].to_numpy(dtype=float), out["rob_gap_pp_2s"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# 1) Eventos completos
# ---------------------------------------------------------------------------

def eventos_completos(monthly: pd.DataFrame, quarterly: pd.DataFrame,
                      cfg: Config) -> tuple[pd.DataFrame, dict]:
    specs = [
        ("mensal_lambda_129600", monthly, cfg.monthly_lambda, cfg.monthly_min_obs,
         cfg.warning_window_months, "M"),
        ("trimestral_lambda_400000", quarterly, cfg.quarterly_lambda,
         cfg.quarterly_min_obs, cfg.warning_window_quarters, "Q"),
    ]
    rows: list[dict] = []
    summary: dict = {}
    for name, df, lamb, burn_in, window, freq in specs:
        gap_1s, _ = _gap_series(df, lamb, burn_in)
        result = evaluate_threshold(df["data"], gap_1s, LIMIAR_PP,
                                    RECESSOES_CODACE, window, freq)
        summary[name] = {
            k: result[k] for k in (
                "limiar_pp", "n_periodos_avaliacao", "inicio_avaliacao",
                "fim_avaliacao", "tp", "fp", "fn", "tn", "precisao_periodo",
                "sensibilidade_periodo", "especificidade_periodo",
                "youden_periodo", "taxa_base_janelas",
                "recall_eventos_janelas_completas", "eventos_completos",
                "eventos_sinalizados_completos", "episodios_alerta",
                "episodios_falsos",
            )
        }
        summary[name]["episodios"] = result["episodios"]
        for event in result["eventos"]:
            if not event["janela_completa"]:
                continue
            rows.append({
                "especificacao": name,
                "frequencia": freq,
                "lambda": lamb,
                "burn_in_periodos": burn_in,
                "janela_periodos": window,
                "limiar_pp": LIMIAR_PP,
                **event,
                "episodios_falsos_total_especificacao": result["episodios_falsos"],
                "episodios_alerta_total_especificacao": result["episodios_alerta"],
            })
    return pd.DataFrame(rows), summary


# ---------------------------------------------------------------------------
# 2) Sensibilidade (limiar fixo)
# ---------------------------------------------------------------------------

def sensibilidade(monthly: pd.DataFrame, quarterly: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    plans = [
        # nome, df, freq, lambdas, burn-ins, janelas
        ("mensal", monthly, "M", (1_600.0, 129_600.0, 32_400_000.0),
         (36, 60, 84), (12, 24, 36)),
        ("trimestral", quarterly, "Q", (1_600.0, 400_000.0),
         (12, 20, 28), (4, 8, 12)),
    ]
    for name, df, freq, lambdas, burn_ins, windows in plans:
        for lamb in lambdas:
            gap_full, _ = _gap_series(df, lamb, min(burn_ins))
            for burn_in in burn_ins:
                gap = _mask_burn_in(gap_full, burn_in)
                for window in windows:
                    r = evaluate_threshold(df["data"], gap, LIMIAR_PP,
                                           RECESSOES_CODACE, window, freq)
                    rows.append({
                        "frequencia": name,
                        "lambda": lamb,
                        "burn_in_periodos": burn_in,
                        "janela_periodos": window,
                        "janela_meses_equivalente": window if freq == "M" else 3 * window,
                        "limiar_pp": LIMIAR_PP,
                        "n_periodos_avaliacao": r["n_periodos_avaliacao"],
                        "tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "tn": r["tn"],
                        "precisao_periodo": r["precisao_periodo"],
                        "sensibilidade_periodo": r["sensibilidade_periodo"],
                        "especificidade_periodo": r["especificidade_periodo"],
                        "youden_periodo": r["youden_periodo"],
                        "taxa_base_janelas": r["taxa_base_janelas"],
                        "recall_eventos_janelas_completas":
                            r["recall_eventos_janelas_completas"],
                        "eventos_completos": r["eventos_completos"],
                        "eventos_sinalizados_completos":
                            r["eventos_sinalizados_completos"],
                        "episodios_alerta": r["episodios_alerta"],
                        "episodios_falsos": r["episodios_falsos"],
                    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3) Custo-perda (exercício de decisão, não validação)
# ---------------------------------------------------------------------------

def custo_perda_grade(grid: pd.DataFrame, razoes: Sequence[float] = RAZOES_CUSTO) -> pd.DataFrame:
    """Adiciona custo total por período para cada razão FN:FP."""
    out = grid.copy()
    for razao in razoes:
        col = f"custo_total_fn{razao:g}_fp1"
        out[col] = razao * out["fn"] + out["fp"]
        out[f"custo_por_100_periodos_fn{razao:g}_fp1"] = (
            100.0 * out[col] / out["n_periodos_avaliacao"]
        )
    return out


def escolher_limiar_custo(grade: pd.DataFrame, razao: float) -> dict:
    """Limiar de menor custo; em empate, o maior limiar (menos alertas)."""
    col = f"custo_total_fn{razao:g}_fp1"
    best = grade[col].min()
    chosen = grade[np.isclose(grade[col], best)].sort_values("limiar_pp").iloc[-1]
    return {"razao_custo_fn_fp": float(razao), "custo_minimo": float(best),
            "limiar_escolhido_pp": float(chosen["limiar_pp"]), "_row": chosen}


def custo_perda(monthly: pd.DataFrame, quarterly: pd.DataFrame,
                cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    thresholds = cfg.threshold_grid_pp
    specs = [
        ("mensal_lambda_129600", monthly, cfg.monthly_lambda, cfg.monthly_min_obs,
         cfg.warning_window_months, "M"),
        ("trimestral_lambda_400000", quarterly, cfg.quarterly_lambda,
         cfg.quarterly_min_obs, cfg.warning_window_quarters, "Q"),
    ]
    grades: list[pd.DataFrame] = []
    summary_rows: list[dict] = []
    for name, df, lamb, burn_in, window, freq in specs:
        gap_1s, _ = _gap_series(df, lamb, burn_in)
        grid = threshold_grid(df["data"], gap_1s, thresholds, RECESSOES_CODACE,
                              window, freq)
        grid = custo_perda_grade(grid)
        grid.insert(0, "especificacao", name)
        grades.append(grid)

        at_2 = grid[np.isclose(grid["limiar_pp"], LIMIAR_PP)].iloc[0]
        n_pos = int(at_2["tp"] + at_2["fn"])
        n_neg = int(at_2["tn"] + at_2["fp"])
        for razao in RAZOES_CUSTO:
            choice = escolher_limiar_custo(grid, razao)
            row = choice.pop("_row")
            summary_rows.append({
                "especificacao": name,
                **choice,
                "precisao_no_limiar_escolhido": float(row["precisao_periodo"]),
                "sensibilidade_no_limiar_escolhido": float(row["sensibilidade_periodo"]),
                "youden_no_limiar_escolhido": float(row["youden_periodo"]),
                "recall_eventos_no_limiar_escolhido":
                    float(row["recall_eventos_janelas_completas"]),
                "proporcao_periodos_em_alerta_no_limiar_escolhido":
                    float(row["proporcao_periodos_em_alerta"]),
                "custo_limiar_2pp": float(razao * at_2["fn"] + at_2["fp"]),
                "custo_nunca_alertar": float(razao * n_pos),
                "custo_sempre_alertar": float(n_neg),
                "economia_vs_nunca_alertar_frac":
                    1.0 - choice["custo_minimo"] / (razao * n_pos) if n_pos else np.nan,
                "interpretacao": ("Exercício de decisão na mesma amostra; "
                                  "não é validação fora da amostra."),
            })
    return pd.concat(grades, ignore_index=True), pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------------
# 4) Revisões one-sided vs two-sided
# ---------------------------------------------------------------------------

def _episodios_bool(dates: pd.Series, mask: np.ndarray, tipo: str) -> list[dict]:
    """Episódios contíguos (índices consecutivos) em que ``mask`` é True."""
    episodes: list[dict] = []
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return episodes
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i == prev + 1:
            prev = i
            continue
        episodes.append({"tipo": tipo,
                         "inicio": dates.iloc[start].date().isoformat(),
                         "fim": dates.iloc[prev].date().isoformat(),
                         "duracao_periodos": prev - start + 1})
        start = prev = i
    episodes.append({"tipo": tipo,
                     "inicio": dates.iloc[start].date().isoformat(),
                     "fim": dates.iloc[prev].date().isoformat(),
                     "duracao_periodos": prev - start + 1})
    return episodes


def revisoes_spec(dates: pd.Series, gap_1s: Sequence[float],
                  gap_2s: Sequence[float], limiar_pp: float = LIMIAR_PP) -> tuple[dict, list[dict]]:
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    g1 = np.asarray(gap_1s, dtype=float)
    g2 = np.asarray(gap_2s, dtype=float)
    valid = np.isfinite(g1) & np.isfinite(g2)
    rev = g2 - g1  # revisão da vintage final em relação ao tempo real
    abs_rev = np.abs(rev[valid])
    sign_change = valid & (np.sign(g1) != np.sign(g2)) & (g1 != 0) & (g2 != 0)
    class_change = valid & ((g1 >= limiar_pp) != (g2 >= limiar_pp))
    summary = {
        "n_periodos_com_gap_1s": int(valid.sum()),
        "inicio": d[valid].min().date().isoformat(),
        "fim": d[valid].max().date().isoformat(),
        "revisao_media_pp_2s_menos_1s": float(np.mean(rev[valid])),
        "erro_medio_absoluto_pp": float(np.mean(abs_rev)),
        "rmse_revisao_pp": float(np.sqrt(np.mean(rev[valid] ** 2))),
        "quantis_revisao_absoluta_pp": {
            f"p{int(q)}": float(np.percentile(abs_rev, q)) for q in (50, 90, 95)
        },
        "revisao_absoluta_maxima_pp": float(abs_rev.max()),
        "data_revisao_absoluta_maxima":
            d.iloc[int(np.nanargmax(np.where(valid, np.abs(rev), np.nan)))].date().isoformat(),
        "correlacao_gap_1s_2s": float(np.corrcoef(g1[valid], g2[valid])[0, 1]),
        "periodos_mudanca_sinal": int(sign_change.sum()),
        "fracao_mudanca_sinal": float(sign_change.sum() / valid.sum()),
        "periodos_mudanca_classificacao_limiar": int(class_change.sum()),
        "fracao_mudanca_classificacao_limiar": float(class_change.sum() / valid.sum()),
        "limiar_pp": float(limiar_pp),
    }
    episodes = (_episodios_bool(d, sign_change, "mudanca_de_sinal")
                + _episodios_bool(d, class_change, "mudanca_de_classificacao_limiar"))
    return summary, episodes


def revisoes(monthly: pd.DataFrame, quarterly: pd.DataFrame,
             cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    specs = [
        ("mensal_lambda_129600", monthly, cfg.monthly_lambda, cfg.monthly_min_obs),
        ("trimestral_lambda_400000", quarterly, cfg.quarterly_lambda,
         cfg.quarterly_min_obs),
    ]
    rows, episode_rows, summary = [], [], {}
    for name, df, lamb, burn_in in specs:
        gap_1s, gap_2s = _gap_series(df, lamb, burn_in)
        s, episodes = revisoes_spec(df["data"], gap_1s, gap_2s)
        summary[name] = s
        flat = {k: v for k, v in s.items() if k != "quantis_revisao_absoluta_pp"}
        flat.update({f"revisao_abs_{k}_pp": v
                     for k, v in s["quantis_revisao_absoluta_pp"].items()})
        rows.append({"especificacao": name, **flat})
        episode_rows.extend({"especificacao": name, **e} for e in episodes)
    return pd.DataFrame(rows), pd.DataFrame(episode_rows), summary


# ---------------------------------------------------------------------------
# 5) Projeção pseudo-fora-da-amostra rolante
# ---------------------------------------------------------------------------

def _ols_slope_intercept(y: np.ndarray, t_years: np.ndarray) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(t_years)), t_years])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(coef[0]), float(coef[1])


def previsoes_oos(monthly: pd.DataFrame, cfg: Config,
                  horizontes: Sequence[int] = HORIZONTES_MESES,
                  origem_minima: str = "2010-01-01",
                  trend_start: str = "2004-01-01",
                  min_obs_tendencia: int = 72) -> pd.DataFrame:
    """Previsões rolantes sem vazamento.

    Em cada origem ``t``: tendência HP one-sided até ``t``; inclinação OLS
    expansiva de ``trend_start`` até ``t``; AR(1) do gap one-sided até ``t``.
    Nada posterior a ``t`` entra nos preditores. O alvo é o nível e o gap
    one-sided realizados em ``t+h``.
    """
    df = add_gap_columns(monthly, "credito_pib", cfg.monthly_lambda,
                         cfg.monthly_min_obs, "mensal").reset_index(drop=True)
    dates = df["data"]
    y = df["credito_pib"].to_numpy(dtype=float)
    trend_hp = df["mensal_tendencia_1s"].to_numpy(dtype=float)
    gap = df["mensal_gap_pp_1s"].to_numpy(dtype=float)
    trend_start_idx = int(np.flatnonzero(dates >= pd.Timestamp(trend_start))[0])
    first_origin = int(np.flatnonzero(dates >= pd.Timestamp(origem_minima))[0])
    max_h = max(horizontes)

    rows: list[dict] = []
    for t in range(first_origin, len(df) - max_h):
        if not np.isfinite(gap[t]):
            continue
        # Inclinação/intercepto somente com dados até t.
        # Tempo em anos desde trend_start (origem coerente com a previsão).
        t_years = np.arange(t + 1 - trend_start_idx, dtype=float) / 12.0
        if len(t_years) < min_obs_tendencia:
            continue
        _intercept, slope = _ols_slope_intercept(y[trend_start_idx:t + 1], t_years)
        # AR(1) somente com gap até t.
        ar_intercept, phi_raw, innovations = fit_ar1(gap[:t + 1])
        phi = float(np.clip(phi_raw, -0.99, 0.99))
        mu = ar_intercept / (1.0 - phi) if abs(phi) < 1 else gap[t]
        sigma = float(np.std(innovations, ddof=1)) if len(innovations) > 1 else np.nan

        for h in horizontes:
            target = t + h
            if not (np.isfinite(y[target]) and np.isfinite(gap[target])):
                continue
            gap_ar = mu + (phi ** h) * (gap[t] - mu)
            trend_path = trend_hp[t] + slope * h / 12.0
            level_ar = trend_path + gap_ar
            level_naive = y[t]
            gap_naive = gap[t]
            # Tendência simples ancorada no nível corrente (drift expansivo):
            # y_t + inclinação*h/12, sem reversão do gap. Ancorar evita que o
            # benchmark seja apenas a reta OLS histórica deslocada do nível.
            level_trend = y[t] + slope * h / 12.0
            gap_trend = level_trend - trend_path
            # Variância analítica do erro h-passos do AR(1) (sem incerteza
            # de parâmetros/tendência): sigma^2 * sum phi^(2j).
            var_h = sigma ** 2 * float(np.sum(phi ** (2 * np.arange(h))))
            sd_h = math.sqrt(var_h) if np.isfinite(var_h) else np.nan
            rows.append({
                "origem": dates.iloc[t].date().isoformat(),
                "alvo": dates.iloc[target].date().isoformat(),
                "horizonte_meses": int(h),
                "nivel_realizado": float(y[target]),
                "gap_realizado_pp": float(gap[target]),
                "nivel_ar1_tendencia": float(level_ar),
                "gap_ar1_tendencia_pp": float(gap_ar),
                "nivel_ingenuo": float(level_naive),
                "gap_ingenuo_pp": float(gap_naive),
                "nivel_tendencia_ancorada": float(level_trend),
                "gap_tendencia_ancorada_pp": float(gap_trend),
                "ar1_phi_origem": phi,
                "ar1_phi_bruto_origem": float(phi_raw),
                "inclinacao_tendencia_pp_ano_origem": float(slope),
                "ar1_intervalo80_inf": float(level_ar - 1.2816 * sd_h),
                "ar1_intervalo80_sup": float(level_ar + 1.2816 * sd_h),
                "ar1_intervalo95_inf": float(level_ar - 1.96 * sd_h),
                "ar1_intervalo95_sup": float(level_ar + 1.96 * sd_h),
                "ar1_desvio_previsao_pp": float(sd_h),
            })
    return pd.DataFrame(rows)


def _metricas(erro: np.ndarray) -> dict:
    erro = np.asarray(erro, dtype=float)
    erro = erro[np.isfinite(erro)]
    return {
        "n_origens": int(len(erro)),
        "rmse": float(np.sqrt(np.mean(erro ** 2))) if len(erro) else np.nan,
        "mae": float(np.mean(np.abs(erro))) if len(erro) else np.nan,
        "vies_medio": float(np.mean(erro)) if len(erro) else np.nan,
    }


def resumo_oos(previsoes: pd.DataFrame) -> pd.DataFrame:
    modelos = {
        "ar1_tendencia": ("nivel_ar1_tendencia", "gap_ar1_tendencia_pp"),
        "ingenuo": ("nivel_ingenuo", "gap_ingenuo_pp"),
        "tendencia_ancorada": ("nivel_tendencia_ancorada", "gap_tendencia_ancorada_pp"),
    }
    rows: list[dict] = []
    for h, part in previsoes.groupby("horizonte_meses"):
        for amostra, sub in (("todas_origens_mensais", part),
                             ("origens_espacadas_h", part.iloc[:: int(h)])):
            naive_rmse_nivel = _metricas(
                sub["nivel_realizado"] - sub["nivel_ingenuo"])["rmse"]
            naive_rmse_gap = _metricas(
                sub["gap_realizado_pp"] - sub["gap_ingenuo_pp"])["rmse"]
            for modelo, (col_nivel, col_gap) in modelos.items():
                m_nivel = _metricas(sub["nivel_realizado"] - sub[col_nivel])
                m_gap = _metricas(sub["gap_realizado_pp"] - sub[col_gap])
                row = {
                    "horizonte_meses": int(h),
                    "amostra_origens": amostra,
                    "modelo": modelo,
                    "n_origens": m_nivel["n_origens"],
                    "rmse_nivel": m_nivel["rmse"],
                    "mae_nivel": m_nivel["mae"],
                    "vies_nivel": m_nivel["vies_medio"],
                    "rmse_nivel_relativo_ingenuo":
                        m_nivel["rmse"] / naive_rmse_nivel if naive_rmse_nivel else np.nan,
                    "rmse_gap_pp": m_gap["rmse"],
                    "mae_gap_pp": m_gap["mae"],
                    "vies_gap_pp": m_gap["vies_medio"],
                    "rmse_gap_relativo_ingenuo":
                        m_gap["rmse"] / naive_rmse_gap if naive_rmse_gap else np.nan,
                }
                if modelo == "ar1_tendencia":
                    for nivel_ic in (80, 95):
                        dentro = (
                            (sub["nivel_realizado"] >= sub[f"ar1_intervalo{nivel_ic}_inf"])
                            & (sub["nivel_realizado"] <= sub[f"ar1_intervalo{nivel_ic}_sup"])
                        )
                        row[f"cobertura_intervalo{nivel_ic}"] = float(dentro.mean())
                        row[f"largura_media_intervalo{nivel_ic}"] = float(
                            (sub[f"ar1_intervalo{nivel_ic}_sup"]
                             - sub[f"ar1_intervalo{nivel_ic}_inf"]).mean())
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figura e execução
# ---------------------------------------------------------------------------

def make_plot(sens: pd.DataFrame, grade: pd.DataFrame, monthly: pd.DataFrame,
              cfg: Config, resumo: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    principal = sens[(sens["frequencia"] == "mensal")
                     & np.isclose(sens["lambda"], cfg.monthly_lambda)
                     & (sens["burn_in_periodos"] == cfg.monthly_min_obs)]
    axes[0, 0].plot(principal["janela_meses_equivalente"], principal["youden_periodo"],
                    marker="o", label="Youden")
    axes[0, 0].plot(principal["janela_meses_equivalente"], principal["precisao_periodo"],
                    marker="s", label="Precisão")
    axes[0, 0].plot(principal["janela_meses_equivalente"], principal["taxa_base_janelas"],
                    marker="^", label="Taxa-base")
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("Mensal λ=129600, limiar 2 p.p.: janela de antecipação")
    axes[0, 0].set_xlabel("Janela (meses)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    for name, part in grade.groupby("especificacao"):
        axes[0, 1].plot(part["limiar_pp"], part["custo_por_100_periodos_fn5_fp1"],
                        marker="o", markersize=3, label=name)
    axes[0, 1].axvline(LIMIAR_PP, color="tab:red", linestyle="--", label="2 p.p.")
    axes[0, 1].set_title("Custo-perda FN:FP = 5:1 (exercício de decisão)")
    axes[0, 1].set_xlabel("Limiar (p.p.)")
    axes[0, 1].set_ylabel("Custo por 100 períodos")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    df = add_gap_columns(monthly, "credito_pib", cfg.monthly_lambda,
                         cfg.monthly_min_obs, "mensal")
    axes[1, 0].plot(df["data"], df["mensal_gap_pp_1s"], label="Gap 1s (tempo real)")
    axes[1, 0].plot(df["data"], df["mensal_gap_pp_2s"], label="Gap 2s (vintage final)")
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].axhline(LIMIAR_PP, color="tab:red", linestyle="--", label="2 p.p.")
    axes[1, 0].set_title("Revisões do gap mensal (p.p.)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    part = resumo[resumo["amostra_origens"] == "todas_origens_mensais"]
    for modelo, sub in part.groupby("modelo"):
        axes[1, 1].plot(sub["horizonte_meses"], sub["rmse_nivel"], marker="o", label=modelo)
    axes[1, 1].set_title("Pseudo-fora-da-amostra: RMSE do nível")
    axes[1, 1].set_xlabel("Horizonte (meses)")
    axes[1, 1].set_ylabel("RMSE (% do PIB)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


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


def run(cfg: Config | None = None) -> dict:
    monthly, quarterly, cfg = load_cached(cfg)
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)

    eventos, eventos_summary = eventos_completos(monthly, quarterly, cfg)
    sens = sensibilidade(monthly, quarterly)
    grade, custo_summary = custo_perda(monthly, quarterly, cfg)
    rev_resumo, rev_episodios, rev_summary = revisoes(monthly, quarterly, cfg)
    previsoes = previsoes_oos(monthly, cfg)
    oos_resumo = resumo_oos(previsoes)

    files = {
        "eventos_completos": out / "robustez_eventos_completos.csv",
        "sensibilidade": out / "robustez_sensibilidade.csv",
        "custo_perda_grade": out / "robustez_custo_perda_grade.csv",
        "custo_perda_resumo": out / "robustez_custo_perda_resumo.csv",
        "revisoes_resumo": out / "robustez_revisoes_resumo.csv",
        "revisoes_episodios": out / "robustez_revisoes_episodios.csv",
        "projecao_oos_previsoes": out / "robustez_projecao_oos_previsoes.csv",
        "projecao_oos_resumo": out / "robustez_projecao_oos_resumo.csv",
        "figura": out / "robustez.png",
        "json": out / "results_robustez.json",
    }
    eventos.to_csv(files["eventos_completos"], index=False)
    sens.to_csv(files["sensibilidade"], index=False)
    grade.to_csv(files["custo_perda_grade"], index=False)
    custo_summary.to_csv(files["custo_perda_resumo"], index=False)
    rev_resumo.to_csv(files["revisoes_resumo"], index=False)
    rev_episodios.to_csv(files["revisoes_episodios"], index=False)
    previsoes.to_csv(files["projecao_oos_previsoes"], index=False)
    oos_resumo.to_csv(files["projecao_oos_resumo"], index=False)
    make_plot(sens, grade, monthly, cfg, oos_resumo, files["figura"])

    result = {
        "metodos_e_limites": {
            "dados": "Somente cache SGS em data/; nenhum download.",
            "limiar_sensibilidade_pp": LIMIAR_PP,
            "custo_perda": ("Exercício de decisão por período na mesma amostra; "
                            "não é validação fora da amostra."),
            "revisoes": ("Gap one-sided contra two-sided da amostra completa "
                         "até ago/2026 (vintage final)."),
            "projecao_oos": ("Origens mensais desde jan/2010; inclinação OLS "
                             "expansiva desde jan/2004 e AR(1) do gap "
                             "reestimados só com o passado da origem; "
                             "intervalos analíticos sem incerteza de "
                             "parâmetros/tendência; erros sobrepostos entre "
                             "origens mensais."),
        },
        "eventos_completos_resumo": eventos_summary,
        "eventos_completos": eventos.to_dict("records"),
        "sensibilidade": sens.to_dict("records"),
        "custo_perda_resumo": custo_summary.to_dict("records"),
        "revisoes": rev_summary,
        "projecao_oos_resumo": oos_resumo.to_dict("records"),
        "arquivos": {k: str(v) for k, v in files.items()},
    }
    files["json"].write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    resultado = run()
    print(json.dumps(_jsonable({
        "eventos": resultado["eventos_completos_resumo"],
        "custo_perda": resultado["custo_perda_resumo"],
        "revisoes": resultado["revisoes"],
        "projecao_oos": resultado["projecao_oos_resumo"],
    }), ensure_ascii=False, indent=2))
