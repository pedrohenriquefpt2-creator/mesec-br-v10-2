# MESEC-BR v10.2

Código-fonte do **Modelo Estocástico Simplificado da Expansão do Crédito e a Ocorrência de Crises Econômicas no Brasil (MESEC-BR)**, desenvolvido como artefato computacional do Trabalho de Conclusão de Curso de Pedro Henrique Almeida Soares, Licenciatura em Matemática do Instituto Federal de Educação, Ciência e Tecnologia do Ceará (IFCE), Campus Canindé.

O pipeline estima uma tendência linear para a razão crédito/PIB no período pré-pandemia, calcula o *credit-to-GDP gap* com filtro Hodrick–Prescott unilateral e bilateral, calibra limiares de alerta em recessões datadas pelo Codace, realiza simulações por *bootstrap* e produz uma projeção *ensemble* para dezembro de 2027. Como extensões de robustez, inclui análise de inadimplência, Johansen/VECM, regressões multivariadas M0–M3 e um modelo Logit complementar.

## Arquivos principais

| Arquivo | Descrição |
|---|---|
| `MESEC_BR_10_2.ipynb` | Notebook executado, com o código, o relatório final e as figuras geradas. É a versão indicada para leitura pela banca. |
| `mesec_br.py` | Mesmo código principal do notebook em formato de módulo Python, para leitura e execução fora do Jupyter/Colab. |
| `requirements.txt` | Bibliotecas Python necessárias. |
| `CITATION.cff` | Metadados para citação do código. |
| `data/README.md` | Descrição dos arquivos de entrada esperados. |

## Estrutura do código

O código principal está organizado em blocos funcionais:

1. **Configuração** — classes `Paths`, `ModelParams` e `Results`, com caminhos, parâmetros, limiares, cenários e datas das recessões.
2. **Ambiente e utilidades** — leitura de números em formato brasileiro, detecção do Google Colab, criação da pasta de saída, estilo e salvamento das figuras.
3. **Filtro HP e carga dos dados** — `hp_one_sided`, `load_macro` e `prepare_credit_series`.
4. **Tendência e diagnósticos** — `estimate_linear_trend` e `run_diagnostics`, incluindo ADF, KPSS, Durbin–Watson e Shapiro–Wilk.
5. **Simulação estocástica** — *bootstrap* simples, *Moving Block Bootstrap*, *bootstrap* do gap, cenário de quebra, intervalo do gap máximo e `ensemble_2027`.
6. **Extensões multivariadas** — inadimplência, Johansen, Granger, VECM e modelo M3.
7. **Calibração e previsão** — avaliação de limiares nas recessões Codace, calibração estendida para seis recessões, Logit e validação *walk-forward*.
8. **Figuras** — funções `plot_fig01_historico` até `plot_fig21_ensemble_2027`, reunidas em `plot_all`.
9. **Exportação e execução** — `export_results` grava os resultados estruturados e `main` executa o pipeline completo.

## Arquivos de entrada

Por padrão, o código procura, na pasta-base de execução, os seguintes arquivos exportados do Sistema Gerenciador de Séries Temporais (SGS) do Banco Central do Brasil:

| Arquivo esperado | Uso |
|---|---|
| `STP-20261016034615839.csv` | Arquivo macroeconômico principal. |
| `STP-20261016044124455.csv` | Arquivo complementar de inadimplência. |

O arquivo macroeconômico deve ser um CSV separado por ponto e vírgula, em codificação `latin1`, com as colunas na seguinte ordem:

```text
data; ipca; selic; pib_mensal; pib_12m; ipca_12m;
credito_total; credito_pib; desemprego;
cred_amplo_pib; cred_amplo_pf_pj_pib
```

A coluna `data` deve estar no formato `MM/AAAA`. Os nomes e caminhos podem ser alterados na classe `Paths`, no início do código.

> Os arquivos CSV de entrada não fazem parte deste pacote inicial. Para reproduzir integralmente os resultados, eles devem ser colocados na pasta-base indicada em `Paths` — no Google Colab, em `/content/drive/MyDrive`; localmente, na pasta de onde o código é executado, salvo alteração de `Paths.base`.

## Como executar

### Google Colab

1. Abra `MESEC_BR_10_2.ipynb` no Google Colab.
2. Coloque os dois arquivos CSV de entrada na raiz do Google Drive (`MyDrive`), ou ajuste `Paths` para a pasta em que eles estiverem.
3. Execute a primeira célula. O código monta o Drive, lê os dados, executa o pipeline, imprime o relatório final e exibe as figuras.
4. A segunda célula é opcional: ela compacta as figuras PNG geradas em `output_mesec` e inicia o download do ZIP.

### Execução local

Requer Python 3.11 ou compatível.

```bash
python -m pip install -r requirements.txt
python mesec_br.py
```

Antes da execução local, coloque os CSVs de entrada na pasta do projeto ou ajuste `Paths.base`, `Paths.macro_csv` e `Paths.inad_csv`.

## Saídas geradas

Os resultados são gravados em `output_mesec/`:

- `results.json` — parâmetros, resultados centrais, prova estatística, calibração, Logit, validação das crises e projeção *ensemble*;
- `calibracao_limiar_robusta.csv` — grade de calibração dos limiares;
- `calibracao_limiar_estendida_6crises.csv` — calibração nas seis recessões Codace;
- `fig01_historico.png` até `fig21_ensemble_2027.png` — figuras do trabalho, em PNG com 300 dpi.

## Parâmetros centrais e reprodutibilidade

- Tendência linear estimada de janeiro de 2004 a dezembro de 2019.
- Filtro HP principal com `λ = 1600`.
- Limiar operacional adotado: `0,50%`.
- Limiar clássico de referência: `2,00%`.
- Simulações: `2.000` trajetórias.
- Semente aleatória: `42`.
- *Moving Block Bootstrap* com blocos de `6` meses.
- Projeção até dezembro de 2027.

## Citação

SOARES, Pedro Henrique Almeida. **MESEC-BR — Modelo Estocástico Simplificado da Expansão do Crédito e a Ocorrência de Crises Econômicas no Brasil**. Versão 10.2. Canindé: Instituto Federal de Educação, Ciência e Tecnologia do Ceará, 2026. Código-fonte em Python/Jupyter Notebook. Disponível em: <https://github.com/pedrohenriquefpt2-creator/mesec-br-v10-2>.

## Autoria

Pedro Henrique Almeida Soares — IFCE, Campus Canindé.
