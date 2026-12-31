# Dados SGS/BCB

Cache das séries usadas pelo MESEC-BR v11.1.0, extraídas da API pública do
SGS e congeladas até ago/2026. Cada CSV tem um arquivo `.metadata.json`
correspondente com código SGS, URL consultada, período solicitado, instante de
extração e caminho do cache.

Os metadados atuais não contêm campo de hash. Os SHA-256 abaixo foram
calculados sobre os CSVs congelados e servem para detectar alterações locais
antes de reproduzir os resultados.

Séries principais: 20622 (crédito/PIB), 20539 (saldo de crédito), 4382
(PIB acumulado em 12 meses), 21082/21083/21084 (inadimplência total/PJ/PF),
4189 (Selic efetiva), 13522 (IPCA 12 meses), 24369 (desocupação) e
29034/29037/29038 (comprometimento e endividamento das famílias).

| Arquivo | SHA-256 |
|---|---|
| `sgs_13522.csv` | `0597bc04294a600f6fa65f8fcc84543049962ae19f570b852b3984b027ef79b3` |
| `sgs_20539.csv` | `76f022f2d98bfb506dcd4c1c5bbd5a5242aa1fe0415a8498f91afd102003aa3e` |
| `sgs_20622.csv` | `9b2b7319be0c1681085bcd611f87b739051800bd3beeb18c9950a22c0cc59280` |
| `sgs_21082.csv` | `8309f3fee4c9dbd9c7fb1e5260f4e4f041aefb0911746ca0260c4e4efaf72e0c` |
| `sgs_21083.csv` | `e32794540f323c1dc15447acd601924d0e07380cbf843feb582176455d3f7b08` |
| `sgs_21084.csv` | `f178239cd162c9b50f5de8f95c39ecc4ac3ca64277b24f39360801297bac10b3` |
| `sgs_24369.csv` | `e572822c9ca9743e9973eb5aeadda238074cc1b2c5490c24804da702f96aa160` |
| `sgs_29034.csv` | `ed23bf46602cfb6d6956f71a11e3a8133d98abbcd1f56d6bb7331823ba44f7e5` |
| `sgs_29037.csv` | `23e0e488677cbe077193e1e0dd137ae428a4099e97274f09049182e5e960bdad` |
| `sgs_29038.csv` | `132ee6e657210fc63aa009c7261b5c2642c6e4f63c62801567aac6571c3d4036` |
| `sgs_4189.csv` | `55d1e3b99bc3ba1a865789d95c1abe04ac31c57deffeb6579029ad3bb0aef44f` |
| `sgs_4382.csv` | `3ebe09be301cfd942c59f3f935824cb8dec633c4050a37cd92687ab35efdc702` |

Conferência:

```bash
sha256sum data/*.csv
```

Para atualizar o cache, a partir da raiz do repositório:

```bash
.venv/bin/python mesec_br.py --extensions --refresh-data
```

Atenção: atualizar sobrescreve CSVs e metadados e deixa de reproduzir a
amostra congelada. Revisões do SGS/BCB podem alterar valores históricos.
