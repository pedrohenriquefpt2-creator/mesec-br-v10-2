# Robustez MESEC-BR — resultados e limites

Módulo: `robustez.py` (somente cache SGS em `data/`; sem download).
Saídas: `output/results_robustez.json`, CSVs `output/robustez_*.csv` e
`output/robustez.png`. Limiar fixo de 2 p.p. fora do exercício custo-perda.

## 1. Eventos completos (janela 24 meses / 8 trimestres)

Mensal λ=129600 (burn-in 60): recall 1/4, 3 episódios falsos em 5 de alerta.
Máximos pré-recessão: 2003 = 1,33 p.p.; 2008–2009 = 3,21 p.p. (primeiro
alerta nov/2006, antecedência de 23 meses); 2014–2016 = 0,15 p.p.;
2020 = 1,53 p.p.

Trimestral λ=400000 (burn-in 20): recall 3/4, 1 episódio falso em 3.
Máximos: 2003 = 2,09 p.p. (alerta set/2002, 3 trimestres);
2008–2009 = 9,24 p.p. (dez/2006, 7 trimestres);
2014–2016 = 6,97 p.p. (jun/2012, 7 trimestres); 2020 = −5,42 p.p.
O recall trimestral maior vem com precisão por período de 36,2%, abaixo
da taxa-base de 42,1% (Youden = −0,151): não é evidência de alerta útil.

## 2. Sensibilidade (45 combinações)

Mensal principal, janela 12/24/36 meses: precisão 40,0% / 53,3% / 86,7%,
taxa-base 21,1% / 42,1% / 59,2%, Youden 0,150 / 0,061 / 0,150 e recall
de eventos 1/4 / 1/4 / 2/4. Janela maior infla precisão e taxa-base
mecanicamente; não comparar precisão entre janelas sem a taxa-base.

Na janela de 24 meses, λ mensal 1600 nunca alerta (recall 0/4–0/5);
λ=129600 tem Youden entre 0,024 e 0,137 conforme o burn-in (36/60/84);
λ=32.400.000 eleva o recall (até 4/5) com Youden negativo (−0,258 a
−0,023). Trimestral λ=1600: Youden 0,061–0,180 e recall 1/5–1/3;
λ=400000: Youden −0,217 a −0,008 e recall 2/3–4/5. Conclusão: recall
alto é comprado com alertas quase permanentes; nenhuma combinação
domina em precisão, Youden e recall ao mesmo tempo.

## 3. Custo-perda (exercício de decisão, não validação)

Custo por período, limiar escolhido e avaliado na mesma amostra.
Mensal: FN:FP 1:1 escolhe 2,50 p.p.; 2:1, 5:1 e 10:1 escolhem 0,00 p.p.
(alerta em 43,4% dos períodos, precisão 50,5%, Youden 0,150).
Trimestral: 1:1 e 2:1 escolhem 5,00 p.p. (precisão 51,7%, Youden
0,151, recall 2/4); 5:1 e 10:1 escolhem 0,25 p.p. (alerta em 78,9%
dos trimestres). Em 5:1, o custo mínimo mensal é 279 contra 414 no
limiar de 2 p.p. e 480 nunca alertando; o trimestral é 76 contra 105
e 160. Isso quantifica a troca sob preferências declaradas; não prova
que esses limiares funcionariam fora da amostra.

## 4. Revisões one-sided vs two-sided (vintage final)

Mensal (315 meses): erro médio absoluto 1,35 p.p., p50/p90/p95 da
revisão absoluta 0,86 / 3,03 / 3,40 p.p., máxima 4,05 p.p. (mai/2016),
correlação 1s–2s de apenas 0,305. Sinal muda em 121 meses (38,4%, 15
episódios) e a classificação no limiar de 2 p.p. muda em 47 meses
(14,9%, 8 episódios).

Trimestral (105 trimestres): erro médio absoluto 4,19 p.p., p50/p90/p95
3,59 / 9,66 / 10,12 p.p., máxima 10,25 p.p. (set/2006), correlação
0,387. Sinal muda em 40 trimestres (38,1%) e a classificação em 26
(24,8%). O gap em tempo real é, portanto, uma estimativa muito
revisável da vintage final — argumento central contra ler o gap
two-sided histórico como se estivesse disponível na época.

## 5. Projeção pseudo-fora-da-amostra (184 origens mensais, jan/2010–abr/2025)

Mesmo conjunto de origens nos horizontes 6/12/16 meses. Inclinação OLS
expansiva desde jan/2004 e AR(1) do gap reestimados só com o passado.

RMSE do nível (AR(1)+tendência / ingênuo / tendência ancorada):
6m = 1,56 / 1,30 / 1,47; 12m = 2,77 / 2,15 / 2,58;
16m = 3,55 / 2,69 / 3,31. O modelo mecânico perde para o ingênuo no
nível em todos os horizontes (RMSE relativo 1,21 / 1,29 / 1,32) e tem
viés de superprevisão crescente (−0,82 / −1,62 / −2,16, erro =
realizado − previsto), porque a inclinação expansiva carrega a expansão
2004–2014. No gap, empata com o ingênuo (RMSE relativo 1,02 / 1,01 /
0,99). Cobertura dos intervalos analíticos do AR(1): 57% / 43% / 39%
para o nominal de 80% e 73% / 63% / 59% para o de 95% — intervalos
estreitos demais, pois ignoram incerteza de parâmetros, da tendência e
quebras. A subamostra de origens espaçadas pelo horizonte confirma o
padrão. Leitura honesta: a projeção dez/2027 é cenário mecânico, não
previsão validada.

## Limitações

- Poucos eventos completos (4 por especificação principal); recall tem
  resolução de 25 p.p. por evento.
- Janelas pré-recessão sobrepostas e custos por período tratam meses
  vizinhos como observações separadas.
- Revisões comparam com a vintage final (ago/2026), não com vintages
  históricas sucessivas nem com revisões dos dados SGS.
- Erros de projeção de origens mensais são sobrepostos; sem testes de
  significância (Diebold–Mariano com HAC seria o passo seguinte).
- φ do AR(1) foi limitado a 0,99 em 12 das 184 origens (bruto até 0,996).
