# Reprodutibilidade — MESEC-BR v11.1.0

Este documento descreve como reproduzir os resultados versionados sem alterar
silenciosamente a amostra. Ele não substitui `CORRECOES_E_RESULTADOS.md` nem
`EXTENSOES_RESULTADOS.md`, que registram decisões metodológicas e limites.

## Ambiente

- Python 3.10 ou superior é recomendado; o código usa anotações modernas e
  depende de NumPy, pandas, SciPy, statsmodels e Matplotlib.
- As faixas aceitas estão em `requirements.txt`. Elas não são um lockfile:
  instalações futuras dentro das faixas podem produzir diferenças numéricas
  pequenas. Para auditoria estrita, registre `python --version` e
  `pip freeze` junto aos resultados.
- `pytest` é dependência de desenvolvimento e é instalado separadamente pelo
  comando de setup, não pelo `requirements.txt` de execução.

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt pytest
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

A suíte versionada contém oito testes: cinco do núcleo e três das extensões.
Ela verifica propriedades e contratos internos importantes, mas não prova
validade econômica, capacidade preditiva nem ausência de erros fora dos casos
cobertos.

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
| `output/results_corrigido.json` | `7283d029995d3e67919107834b38ac3ce762bea4ea2e165d34592215f9cf7c44` |
| `output/results_extensoes.json` | `9e66d67fbdbeba72a2df9e1167de851dbdd12be05270e409a148a93cd63bed82` |

Uma reexecução pode alterar formatação, metadados temporais ou últimos dígitos
numéricos conforme versões das bibliotecas; por isso, divergência de hash das
saídas exige comparação de conteúdo, não apenas rejeição automática.

## Saídas esperadas

- `output/results_corrigido.json` — núcleo, tendência, gaps, métricas,
  validação e projeções por cenários.
- `output/results_extensoes.json` — CCF, projeções locais, VAR/Granger, gate
  Johansen/VECM, M0–M3 e Logit Firth.
- CSVs de calibração e séries do gap em `output/`.
- `MESEC_BR_11_1.ipynb` — notebook de leitura/execução resumida; os scripts e
  JSONs são a fonte primária de auditoria.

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
6. Dependências são declaradas por faixas, sem lockfile nem imagem de contêiner.
7. Não há CI versionado neste pacote local; testes devem ser executados pelo
   usuário antes de comparar resultados.

## Licença

Nenhuma licença foi escolhida para esta versão. Não há arquivo `LICENSE`, e o
`CITATION.cff` não declara licença. Citar o software não concede, por si só,
permissão de uso, cópia, modificação ou redistribuição além da legislação
aplicável e das regras da plataforma de publicação. A escolha cabe ao autor.
