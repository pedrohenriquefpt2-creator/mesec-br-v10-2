# MESEC-BR v11.2.0

Código-fonte corrigido do TCC **“Modelo Estocástico Simplificado da Expansão
do Crédito e a Ocorrência de Crises Econômicas no Brasil”**, de Pedro Henrique
Almeida Soares (Licenciatura em Matemática, IFCE Campus Canindé).

Esta versão substitui a v10.2 após auditoria metodológica. A v10.2 permanece
no histórico do Git, no commit
`70fda38348b4b58dc1bd5e6289d243ca08587d83`.

## Correções principais

- Gap de crédito em **pontos percentuais**, como no BIS/BCBS.
- Lambda mensal principal de **129600**, com sensibilidades para 1600 e
  32.400.000.
- Versão trimestral separada, tipo BIS, com lambda **400000**.
- Burn-in explícito do filtro HP one-sided e exclusão de janelas incompletas.
- Métricas coerentes por período, taxa-base, episódios, antecedência,
  leave-one-recession-out e validação cronológica.
- Tendência com erros-padrão HAC e diagnósticos.
- Bootstrap AR(1) com intercepto e incerteza paramétrica.
- Ensemble por mistura de trajetórias inteiras.
- Download/cache das séries SGS com metadados; hashes SHA-256 do cache congelado documentados em `data/README.md`.
- Correção da série do PIB acumulado em 12 meses: **4382**, não 4380.

## Extensões redesenhadas

`extensoes.py` implementa:

- CCF pré-branqueada entre gap e inadimplência;
- projeções locais com HAC;
- VAR/Granger em transformações estacionárias;
- gate de integração antes de qualquer Johansen/VECM;
- modelos preditivos M0–M3 com VIF, HAC, amostra comum e embargo temporal;
- Logit Firth pré-especificado, sem Gap², sem pesos arbitrários e sem busca
  de especificação.

Os resultados mostram limites importantes: projeções locais não
significativas, VECM não sustentado pelo gate, M0–M3 sem ganho preditivo fora
da amostra e Logit mal calibrado no walk-forward. Ver
`CORRECOES_E_RESULTADOS.md` e `EXTENSOES_RESULTADOS.md`.

## Execução

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-lock.txt  # versões exatas testadas
.venv/bin/python -m pytest -q
.venv/bin/python mesec_br.py --extensions
```

Para baixar novamente as séries do SGS:

```bash
.venv/bin/python mesec_br.py --extensions --refresh-data
```

Notebook executado limpo (núcleo, extensões, robustez e inferência final):
`MESEC_BR_11_2.ipynb`. A suíte tem **21 testes** e roda também em CI
(`.github/workflows/tests.yml`, Python 3.12 + lockfile) a cada push/PR.

## Estrutura

- `mesec_br.py` — núcleo empírico corrigido.
- `extensoes.py` — extensões redesenhadas.
- `data/` — cache auditável das séries SGS e metadados.
- `output/` — resultados JSON/CSV gerados até ago/2026.
- `tests/` — 21 testes automatizados (núcleo, extensões, robustez, inferência).
- `requirements-lock.txt` — versões exatas testadas (Python 3.12.3).
- `.github/workflows/tests.yml` — CI rodando a suíte com o lockfile.
- `CORRECOES_E_RESULTADOS.md` — núcleo corrigido e primeiros resultados.
- `EXTENSOES_RESULTADOS.md` — extensões, resultados e limites.

## Principais resultados até ago/2026

- Crédito/PIB SGS 20622: **55,24%**.
- Gap mensal one-sided: **−0,45 p.p.**
- Gap trimestral tipo BIS: **−1,30 p.p.**
- Ensemble de cenários para dez/2027: mediana de **57,58%**, intervalo de
  cenários p05–p95 de **[54,22%; 60,48%]**.
- Ao limiar de 2 p.p., o gap mensal sinaliza 1/4 recessões com janela
  completa; o trimestral sinaliza 3/4, mas com precisão abaixo da taxa-base.

Recall dentro da amostra não é prova de capacidade preditiva, e o intervalo
do ensemble não é um intervalo de confiança frequentista calibrado.

## Reprodutibilidade e licença

O roteiro completo de instalação, execução, testes, verificação de hashes,
dados congelados e limitações está em `REPRODUCIBILITY.md`. Atalhos locais:

```bash
make setup
make test
make run
make hashes
```

**Licença:** MIT — veja o arquivo `LICENSE`.

## Robustez v11.1.0

Execute `.venv/bin/python robustez.py` para gerar sensibilidade, custo-perda, revisões do filtro e avaliação pseudo-fora-da-amostra. Veja `ROBUSTEZ_RESULTADOS.md`.

## Inferência final v11.2.0

Execute `.venv/bin/python inferencia_final.py` para Diebold-Mariano HAC, incerteza das métricas, quebras, sensibilidade do ensemble e indicadores alternativos. Veja `INFERENCIA_FINAL_RESULTADOS.md`. Licença MIT.
