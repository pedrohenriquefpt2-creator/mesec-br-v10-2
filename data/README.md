# Dados de entrada

Os arquivos CSV utilizados pelo MESEC-BR v10.2 são exportações do Sistema Gerenciador de Séries Temporais (SGS) do Banco Central do Brasil.

Por padrão, o código procura:

- `STP-20261016034615839.csv` — arquivo macroeconômico principal;
- `STP-20261016044124455.csv` — arquivo complementar de inadimplência.

No Google Colab, coloque os arquivos na raiz do Google Drive (`MyDrive`). Na execução local, coloque-os na pasta-base configurada em `Paths.base` ou ajuste os nomes e caminhos na classe `Paths`, no início de `mesec_br.py` e do notebook.

O arquivo macroeconômico principal deve estar separado por ponto e vírgula, em codificação `latin1`, com as colunas nesta ordem:

```text
data; ipca; selic; pib_mensal; pib_12m; ipca_12m;
credito_total; credito_pib; desemprego;
cred_amplo_pib; cred_amplo_pf_pj_pib
```

A coluna `data` deve estar no formato `MM/AAAA`.
