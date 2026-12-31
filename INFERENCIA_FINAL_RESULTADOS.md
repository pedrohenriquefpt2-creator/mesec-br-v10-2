# Inferência final MESEC-BR — resultados e limites

Módulo: `inferencia_final.py` (somente cache SGS; sem download).
Saídas: `output/results_inferencia_final.json` e CSVs `output/inferencia_*.csv`.

## 1. Diebold–Mariano HAC/HLN (AR(1)+tendência vs. ingênuo)

- 6 meses: RMSE 1,56 vs. 1,30; DM-HLN=1,49, p bilateral=0,1390, p unilateral (modelo pior)=0,0695 (n=184, lag HAC=5).
- 12 meses: RMSE 2,77 vs. 2,15; DM-HLN=1,13, p bilateral=0,2598, p unilateral (modelo pior)=0,1299 (n=184, lag HAC=11).
- 16 meses: RMSE 3,55 vs. 2,69; DM-HLN=1,00, p bilateral=0,3202, p unilateral (modelo pior)=0,1601 (n=184, lag HAC=15).

Leitura: sinal positivo = modelo pior. Origens mensais sobrepostas e
comparação condicional; não é garantia sobre dez/2027.

## 2. Incerteza das métricas de alerta (limiar 2 p.p.)

- mensal_lambda_129600: recall 1/4 (IC95 exato 0,006–0,806); precisão 0,533 [bloco 24: 0,000–0,824]; Youden 0,061 [-0,143–0,345].
- trimestral_lambda_400000: recall 3/4 (IC95 exato 0,194–0,994); precisão 0,362 [bloco 8: 0,107–0,627]; Youden -0,151 [-0,557–0,277].

Com quatro eventos completos, os intervalos são largos por construção;
o bootstrap em blocos não cria eventos novos nem valida o limiar.

## 3. Quebras estruturais

- Médias da variação anualizada por segmento: 2004-2008=3,17 p.p./ano; 2009-2013=2,23 p.p./ano; 2014-2016=-0,38 p.p./ano; 2017-2019=-0,89 p.p./ano.
- Sup-F de mudança de média da variação: quebra estimada em 2016-01-01, médias 2,50 → -1,70 p.p./ano, p block-bootstrap=0,0045.
- Wald HAC conjunto na variação (2009/2014/2017) e testes individuais
  estão no CSV. Em nível, p-valores são omitidos de propósito: resíduos
  quase integrados gerariam precisão espúria. Datas são ex post.

## 4. Sensibilidade do ensemble

- Dez/2027, pesos iguais: mediana 57,59%, p05–p95 [54,21%; 60,51%].
- No simplex com passo 0,25, a mediana de dez/2027 varia de 55,49% a 59,37%; largura p05–p95 de 3,85 a 6,84 p.p.
- Pesos são cenários declarados, não probabilidades estimadas.

## 5. Indicadores alternativos (amostra comum trimestral)

Amostra: 2001-03-01 a 2019-12-01, n=76 trimestres, taxa-base=0,421.

- nivel_credito_pib / limiar_fixo_predeclarado: AUC=0,471, precisão média=0,387, precisão=0,286, sensibilidade=0,125, Youden=-0,102, alerta=0,184, eventos=1/4.
- nivel_credito_pib / quantil_expansivo_80_passado: AUC=0,471, precisão média=0,387, precisão=0,372, sensibilidade=0,667, Youden=-0,177, alerta=0,768, eventos=2/3.
- variacao_12m_pp / limiar_fixo_predeclarado: AUC=0,527, precisão média=0,532, precisão=0,452, sensibilidade=0,438, Youden=0,051, alerta=0,408, eventos=2/4.
- variacao_12m_pp / quantil_expansivo_80_passado: AUC=0,527, precisão média=0,532, precisão=0,571, sensibilidade=0,333, Youden=0,146, alerta=0,250, eventos=2/3.
- gap_mensal_pp / limiar_fixo_predeclarado: AUC=0,625, precisão média=0,570, precisão=0,600, sensibilidade=0,188, Youden=0,097, alerta=0,132, eventos=1/4.
- gap_mensal_pp / quantil_expansivo_80_passado: AUC=0,625, precisão média=0,570, precisão=0,636, sensibilidade=0,292, Youden=0,167, alerta=0,196, eventos=2/3.
- gap_trimestral_pp / limiar_fixo_predeclarado: AUC=0,434, precisão média=0,393, precisão=0,362, sensibilidade=0,531, Youden=-0,151, alerta=0,618, eventos=3/4.
- gap_trimestral_pp / quantil_expansivo_80_passado: AUC=0,434, precisão média=0,393, precisão=0,500, sensibilidade=0,333, Youden=0,083, alerta=0,286, eventos=1/3.

AUC/precisão média são rankings históricos com rótulos ex post. A regra
por quantil expansivo usa só o passado para o limiar, mas poucos eventos
e janelas sobrepostas impedem declarar um indicador vencedor operacional.

## Limitações centrais

- Quatro recessões completas; recall muda 25 p.p. por evento.
- Janelas pré-recessão e erros OOS mensais são sobrepostos.
- DM/HAC não corrige seleção de modelo nem quebras futuras.
- Quebras em nível têm inferência frágil por persistência extrema.
- Ensemble continua cenário mecânico, não previsão calibrada.
