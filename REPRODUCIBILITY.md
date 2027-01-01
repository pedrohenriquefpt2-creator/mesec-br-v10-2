# Reprodutibilidade — MESEC-BR v11.2.0

Este documento descreve como reproduzir os resultados versionados sem alterar
silenciosamente a amostra. Ele não substitui `CORRECOES_E_RESULTADOS.md` nem
`EXTENSOES_RESULTADOS.md`, que registram decisões metodológicas e limites.

## Ambiente

- Ambiente testado: **Python 3.12.3** com as versões exatas de
  `requirements-lock.txt` (inclui dependências transitivas e `pytest==9.2.0`):
  NumPy 2.6.0, pandas 3.1.2, SciPy 1.18.1, statsmodels 0.15.0,
  Matplotlib 3.11.2 e scikit-learn 1.10.0.
- `requirements.txt` mantém apenas faixas de compatibilidade para uso
  flexível; para auditoria/reprodução, instale o lockfile.

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-lock.txt
```

Ou, em sistemas com GNU Make:

```bash
make setup
```

## Execução com a amostra congelada

Na raiz do repositório:

```bash
.venv/bin/python mesec_br.py --extensions
```

Esse comando usa os CSVs em `data/` quando eles existem, mantém o fim de
amostra padrão em agosto de 2026 e grava os resultados em `output/`. A semente
padrão das simulações é 42 e o número padrão de simulações é 5.000; ambos estão
definidos na configuração do núcleo. Executar somente o núcleo:

```bash
.venv/bin/python mesec_br.py
```

Opções relevantes:

```bash
.venv/bin/python mesec_br.py --help
.venv/bin/python mesec_br.py --sample-end 2026-08-01 --simulations 5000 --extensions
```

## Atualização dos dados

```bash
.venv/bin/python mesec_br.py --extensions --refresh-data
```

`--refresh-data` consulta novamente a API pública do SGS/BCB e sobrescreve o
cache e os metadados. Portanto, ele **não** é o comando de reprodução da
amostra congelada: revisões posteriores das séries, mudanças de disponibilidade
ou respostas diferentes da API podem alterar dados e resultados. Antes de
atualizar, preserve os hashes abaixo ou trabalhe em uma cópia/branch separada.

## Testes

```bash
.venv/bin/python -m pytest -q
```

A suíte versionada contém **21 testes**: cinco do núcleo, três das extensões,
seis da robustez (incluindo não vazamento temporal) e sete da inferência
final. O workflow `.github/workflows/tests.yml` roda a suíte em CI
(ubuntu-latest, Python 3.12, instalação pelo lockfile) a cada push e
pull request. Os testes verificam propriedades e contratos internos, mas
não provam validade econômica, capacidade preditiva nem ausência de erros
fora dos casos cobertos.

O notebook `MESEC_BR_11_2.ipynb` foi executado limpo de ponta a ponta
(núcleo, extensões, robustez e inferência final) no ambiente do lockfile;
as saídas das células estão gravadas no próprio arquivo. Como
`nbconvert`/`papermill` não fazem parte do lockfile, a execução foi feita
rodando as células de código em ordem, num namespace único, com captura de
stdout — equivalente para este notebook, que não usa magics nem widgets.

## Dados e metadados

Os CSVs em `data/` são o cache congelado das séries SGS até agosto de 2026.
Cada arquivo `sgs_<codigo>.metadata.json` registra código, URL consultada,
período solicitado, instante de extração e caminho do cache. Os metadados
atuais **não contêm** um campo de hash; os SHA-256 dos CSVs congelados estão
listados abaixo e em `data/README.md` para conferência externa.

| Arquivo | SHA-256 |
|---|---|
| `data/sgs_13522.csv` | `0597bc04294a600f6fa65f8fcc84543049962ae19f570b852b3984b027ef79b3` |
| `data/sgs_20539.csv` | `76f022f2d98bfb506dcd4c1c5bbd5a5242aa1fe0415a8498f91afd102003aa3e` |
| `data/sgs_20622.csv` | `9b2b7319be0c1681085bcd611f87b739051800bd3beeb18c9950a22c0cc59280` |
| `data/sgs_21082.csv` | `8309f3fee4c9dbd9c7fb1e5260f4e4f041aefb0911746ca0260c4e4efaf72e0c` |
| `data/sgs_21083.csv` | `e32794540f323c1dc15447acd601924d0e07380cbf843feb582176455d3f7b08` |
| `data/sgs_21084.csv` | `f178239cd162c9b50f5de8f95c39ecc4ac3ca64277b24f39360801297bac10b3` |
| `data/sgs_24369.csv` | `e572822c9ca9743e9973eb5aeadda238074cc1b2c5490c24804da702f96aa160` |
| `data/sgs_29034.csv` | `ed23bf46602cfb6d6956f71a11e3a8133d98abbcd1f56d6bb7331823ba44f7e5` |
| `data/sgs_29037.csv` | `23e0e488677cbe077193e1e0dd137ae428a4099e97274f09049182e5e960bdad` |
| `data/sgs_29038.csv` | `132ee6e657210fc63aa009c7261b5c2642c6e4f63c62801567aac6571c3d4036` |
| `data/sgs_4189.csv` | `55d1e3b99bc3ba1a865789d95c1abe04ac31c57deffeb6579029ad3bb0aef44f` |
| `data/sgs_4382.csv` | `3ebe09be301cfd942c59f3f935824cb8dec633c4050a37cd92687ab35efdc702` |

Conferência local:

```bash
sha256sum data/*.csv
# ou
make hashes
```

Hashes das saídas JSON versionadas antes de uma nova execução:

| Arquivo | SHA-256 |
|---|---|
| `output/results_corrigido.json` | `1cdf00e0c511e4741d9eb4e55807e6c83ca28cbbd99cc36b37fa4c9ddfeffd18` |
| `output/results_extensoes.json` | `f35256f4275a96e05c6619ab140f26611747883ab5234425edc9402ed1708338` |
| `output/results_robustez.json` | `f54bcc108302ec4ba4a0d6a75a2f231c122d4879698f41037eaea9b7f2668a72` |
| `output/results_inferencia_final.json` | `72b27df27faa728634be3d41afe464a7813ecd6a60b35a00c2d4bb163f8df4f7` |

Uma reexecução pode alterar formatação, metadados temporais ou últimos dígitos
numéricos conforme versões das bibliotecas; por isso, divergência de hash das
saídas exige comparação de conteúdo, não apenas rejeição automática.

## Saídas esperadas

- `output/results_corrigido.json` — núcleo, tendência, gaps, métricas,
  validação e projeções por cenários.
- `output/results_extensoes.json` — CCF, projeções locais, VAR/Granger, gate
  Johansen/VECM, M0–M3 e Logit Firth.
- CSVs de calibração e séries do gap em `output/`.
- `MESEC_BR_11_2.ipynb` — notebook executado limpo de ponta a ponta; os
  scripts e JSONs são a fonte primária de auditoria.

## Limitações que afetam a reprodução e a interpretação

1. A amostra é congelada até agosto de 2026; atualizar dados muda o objeto
   reproduzido.
2. O filtro HP one-sided depende de frequência, lambda e burn-in; janelas
   incompletas são excluídas do recall principal.
3. Recall dentro da amostra não é prova de capacidade preditiva.
4. O ensemble é mistura de cenários mecânicos com pesos iguais declarados; seu
   intervalo não é intervalo de confiança frequentista calibrado.
5. As extensões não sustentam VECM nem ganho preditivo robusto fora da amostra;
   o Logit Firth apresentou má calibração no walk-forward.
6. O lockfile fixa versões para Python 3.12; outras versões de Python ou
   plataformas podem resolver rodas (wheels) diferentes e produzir
   diferenças numéricas pequenas. Não há imagem de contêiner.
7. O CI roda os 21 testes, mas não reexecuta o pipeline completo nem o
   notebook; a reprodução integral continua sendo o roteiro local acima.

## Licença

O código é distribuído sob a licença MIT (arquivo `LICENSE`); o
`CITATION.cff` declara `license: MIT`. Citar o software continua sendo a
forma esperada de atribuição acadêmica.
