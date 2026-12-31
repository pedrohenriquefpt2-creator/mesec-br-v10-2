# Extensões redesenhadas — resultados

Amostra congelada até ago/2026. Código em `extensoes.py`; saída completa em
`output/results_extensoes.json`.

## Séries corrigidas

- Inadimplência total/PJ/PF: SGS **21082/21083/21084**.
- Selic efetiva mensal anualizada: **4189**.
- IPCA 12 meses: **13522**.
- Desocupação PNAD Contínua: **24369**.
- Comprometimento de renda: **29034**.
- Endividamento das famílias: **29037**; sem habitacional: **29038**.

Em ago/2026: inadimplência total 5,06%, PJ 3,36%, PF 6,04%; Selic real
ex-post aproximada de 9,33% a.a.; desemprego de 5,3%; comprometimento de
renda de 28,93%; endividamento das famílias de 50,08% da renda de 12 meses.

## CCF pré-branqueada

A antiga CCF em níveis foi substituída por CCF após filtro AR(12) do gap.

- Gap → inadimplência total: pico em lag **-7 meses** (0,322), ou seja,
  inadimplência antecedendo o gap; em +12 meses, correlação de -0,094.
- Gap → inadimplência PJ: pico em lag **+5 meses** (0,221); em +12 meses,
  -0,127.
- Gap → inadimplência PF: pico em lag **-7 meses** (0,319); em +12 meses,
  -0,027.

Não sobrevive a antiga leitura de pico positivo robusto em +12 meses.

## Projeções locais

Regressões da variação futura da inadimplência total sobre o gap atual,
controlando inadimplência, Selic real e variação do desemprego, com HAC.
Nenhum horizonte de 3 a 24 meses foi estatisticamente diferente de zero.
Em 12 meses, coeficiente de **0,011 p.p.** de inadimplência por 1 p.p. de
gap, IC95% [-0,188; 0,210], p=0,915.

## VAR e Granger

VAR em transformações estacionárias com 11 defasagens, escolhido pelo menor
lag até 12 sem autocorrelação residual detectada no Ljung-Box(12).

- Variação do crédito → variação da inadimplência: p=0,176.
- Inadimplência → variação do crédito: p=0,006.
- Selic real → crédito: p=0,404.
- Selic real → inadimplência: p=0,532.
- Desemprego → inadimplência: p=0,079.

Granger é precedência preditiva, não causalidade estrutural.

## Johansen/VECM

O gate de integração não aprovou crédito/PIB com inadimplência total, PJ ou
PF. Portanto, **nenhum VECM foi forçado**. A antiga meia-vida de 2.710 meses
não deve permanecer no TCC.

## M0–M3 preditivos

Alvo: variação do crédito/PIB nos próximos 12 meses. Amostra comum,
embargo de 12 meses e validação expansiva.

| Modelo | R² na amostra | RMSE fora da amostra | RMSE ingênuo |
|---|---:|---:|---:|
| M0 | 0,177 | 3,279 | 2,103 |
| M1 | 0,181 | 3,422 | 2,103 |
| M2 | 0,336 | 3,509 | 2,103 |
| M3 | 0,647 | 4,528 | 2,103 |

Todos perdem para prever variação zero. O M3 tem o maior R² interno e o pior
desempenho temporal: sinal clássico de sobreajuste/regime instável. Não deve
ser usado para cenários de Selic como se fosse modelo estrutural.

## Logit Firth

Especificação prévia: gap, Selic real, variação do desemprego em 12 meses e
inadimplência total; alvo de recessão em t+12; sem Gap², sem pesos 3:1 e sem
busca de especificação.

- AUC na amostra completa: 0,787.
- Walk-forward com embargo: AUC 0,669, apenas 4 meses positivos.
- Brier walk-forward: 0,583, muito pior que a taxa-base (0,042).
- Leave-one-recession-out: probabilidade média de 0,061 para 2014-2016 e
  0,231 para 2020.

O Logit discrimina algum ordenamento, mas é **mal calibrado fora da amostra**
e não deve ser apresentado como instrumento operacional de alerta.

## Conclusão das extensões

As extensões redesenhadas não confirmam a narrativa forte da v10.2. Elas
mostram associações instáveis, ausência de efeito dinâmico robusto do gap
sobre a inadimplência, VECM não sustentado, modelos M0–M3 sem ganho
preditivo e Logit mal calibrado. No TCC, devem virar uma seção curta de
limites e falsificação, não uma bateria de “robustez”.
