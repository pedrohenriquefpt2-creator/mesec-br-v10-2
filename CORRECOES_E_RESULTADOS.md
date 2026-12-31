# Correções do núcleo MESEC-BR e primeiros resultados

Data da extração SGS: 31/12/2026. Amostra congelada até ago/2026 para
comparação com a v10.2.

## Correções implementadas

1. Gap principal em pontos percentuais, não em desvio relativo.
2. Lambda mensal principal 129600; sensibilidades 1600 e 32400000.
3. Versão trimestral tipo BIS com lambda 400000.
4. Burn-in explícito: 60 meses ou 20 trimestres; janelas incompletas fora do
   recall principal.
5. Métricas por período coerentes, taxa-base, episódios, antecedência,
   leave-one-recession-out e validação cronológica.
6. Tendência com erros-padrão HAC e diagnósticos de resíduos.
7. Bootstrap AR(1) com intercepto e reestimação paramétrica.
8. Ensemble por mistura de trajetórias inteiras.
9. Download/cache SGS com hash e validação de contrato.
10. Correção da série do PIB acumulado em 12 meses: **4382**, não 4380.

## Dados

- Crédito/PIB SGS 20622 em ago/2026: **55,24%** (não 55,45%).
- Contrato 20539/4382 contra 20622: diferença média absoluta de
  **0,0024 p.p.** e máxima de **0,0050 p.p.**

## Estado atual corrigido

- Gap mensal one-sided, lambda 129600: **-0,45 p.p.**
- Gap mensal relativo equivalente: **-0,81%**.
- Gap trimestral tipo BIS, lambda 400000, jun/2026: **-1,30 p.p.**

## Limiar de 2 p.p.

Somente quatro recessões têm janela completa após o burn-in: 2003,
2008-2009, 2014-2016 e 2020.

| Especificação | Recall de eventos | Precisão por período | Youden |
|---|---:|---:|---:|
| Mensal, lambda 1600 | 0/4 | sem alertas | 0,000 |
| Mensal, lambda 129600 | 1/4 | 53,3% | 0,061 |
| Mensal, lambda 32400000 | 3/4 | 34,8% | -0,187 |
| Trimestral, lambda 400000 | 3/4 | 36,2% | -0,151 |

A taxa-base das janelas pré-recessão é 42,1%. Portanto, nas especificações
de lambda muito alto, sinalizar 3/4 eventos vem com precisão abaixo da
taxa-base e Youden negativo.

Máximos do gap mensal lambda 129600 nas janelas completas: 2003 = 1,33 p.p.;
2008-2009 = 3,21 p.p.; 2014-2016 = 0,15 p.p.; 2020 = 1,53 p.p.

## Tendência

- Beta 2004-2019: **1,6761 p.p./ano**.
- IC95 convencional: [1,5366; 1,8157].
- IC95 HAC(12): **[1,1330; 2,2193]**.
- R² = 0,7447; sigma = 4,54 p.p.; DW = 0,0050.
- Inclinações por segmento: 2004-2008 = 3,06; 2009-2013 = 2,25;
  2014-2016 = 0,21; 2017-2019 = -0,80 p.p./ano.

## Projeção corrigida

AR(1) do gap mensal: phi = 0,9789; meia-vida aproximada de 32,4 meses.

Ensemble de cenários mecânicos com pesos iguais para dez/2027:

- mediana: **57,58%**;
- intervalo de cenários p05-p95: **[54,22%; 60,48%]**.

Não chamar esse intervalo de IC90% calibrado.

## Conclusão provisória

A tese forte da v10.2 não sobrevive sem reformulação. O resultado corrigido
mostra que a conclusão depende decisivamente de frequência e lambda, que o
limiar trimestral de 2 p.p. sinaliza 2014-2016, mas com muitos falsos
alertas, e que a validação temporal é instável. A contribuição defensável
passa a ser demonstrar essa sensibilidade e a necessidade de declarar
definição, frequência, lambda, burn-in e custo dos falsos alarmes.


As extensões foram posteriormente redesenhadas em `extensoes.py`; ver `EXTENSOES_RESULTADOS.md`.
