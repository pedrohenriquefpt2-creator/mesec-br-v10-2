# Dados SGS/BCB

Cache das séries usadas pelo MESEC-BR v11.0.0, extraídas da API pública do
SGS e congeladas até ago/2026. Cada CSV tem um arquivo `.metadata.json`
correspondente com URL, datas e hash SHA-256.

Séries principais: 20622 (crédito/PIB), 20539 (saldo de crédito), 4382
(PIB acumulado em 12 meses), 21082/21083/21084 (inadimplência total/PJ/PF),
4189 (Selic efetiva), 13522 (IPCA 12 meses), 24369 (desocupação) e
29034/29037/29038 (comprometimento e endividamento das famílias).

Para atualizar o cache: `python mesec_br.py --extensions --refresh-data`.
