# O Kronos tem skill negociável? Uma avaliação empírica de um *foundation model* de candles para previsão de volatilidade em cripto

*Um estudo independente, reprodutível e deliberadamente cético.*

---

## Resumo

[Kronos](https://github.com/shiyu-coder/Kronos) é um *foundation model* para séries financeiras de candles (OHLCV): tokeniza os dados com um quantizador discreto e gera previsões com um Transformer autoregressivo. Como ele amostra **múltiplos cenários futuros**, é tentador usá-lo tanto para prever **direção** quanto **volatilidade**. Este trabalho avalia, com rigor estatístico, se essas previsões carregam skill genuíno e — mais importante — *negociável*, em criptomoedas (foco em BTC/USD horário).

As conclusões, em uma frase: **o Kronos não prevê direção, prevê volatilidade melhor que baselines estatísticas simples de forma robusta e generalizável, agrega informação modesta sobre a própria volatilidade implícita (IV) das opções no curtíssimo prazo, mas esse sinal é pequeno demais para sustentar uma estratégia autônoma — ele é uma *feature*, não uma estratégia.**

No conjunto reproduzível aqui liberado (BTC h1, **n = 7.054**, ago/2025–jun/2026):

| Métrica (horizonte) | 6h | 12h | 24h |
|---|---|---|---|
| Correlação de Spearman: **Kronos** vs RV futura | +0,505 | +0,516 | +0,529 |
| Correlação: **trailing** (baseline) | +0,427 | +0,436 | +0,416 |
| Correlação: **Parkinson** (baseline) | +0,467 | +0,484 | +0,480 |
| **Parcial Kronos \| (trailing + Parkinson)** | **+0,290** | **+0,288** | **+0,308** |
| IC95% da parcial (bootstrap) | [0,27; 0,31] | [0,26; 0,31] | [0,28; 0,33] |
| Skill direcional (assimetria do cone → retorno futuro) | −0,005 | −0,019 | +0,013 |

O sinal de volatilidade sobrevive a controle pelas baselines (parcial ~0,29–0,31, robusto). O sinal direcional é **indistinguível de zero**. E o sinal **generaliza**: replicado em cinco *majors* (BTC, ETH, SOL, XRP, BNB), a parcial é positiva e robusta em todos eles e em todos os horizontes (Seção 5.2), com força específica do ativo (mais forte em BTC e BNB, mais fraca em XRP).

---

## 1. Motivação

*Foundation models* para séries temporais financeiras vêm sendo apresentados como capazes de "prever o mercado". A pergunta prática para quem opera é mais específica e mais dura: **dado um modelo pré-treinado, existe nele alguma informação que eu já não tenha de graça com estatística simples, e essa informação sobra depois de descontar o que o mercado de opções já precifica?** Skill em uma métrica não é skill negociável; e correlação não é P&L.

Este estudo nasceu de um interesse concreto: estratégias de **volatilidade** (*straddles*, *breakouts*) em perpétuos de cripto, onde o que importa não é para onde o preço vai, e sim *o quanto* ele vai se mexer. O Kronos, por amostrar uma distribuição de cenários, produz naturalmente um "cone" de caminhos cuja **largura** é uma previsão de volatilidade. A questão é se essa largura tem valor.

O fio condutor metodológico do trabalho — e a lição mais transferível dele — é simples: **toda métrica nova e sedutora foi mantida ao lado de uma métrica limpa em que confiávamos, justamente para flagrar artefatos.** Essa disciplina pegou três armadilhas que, sem ela, teriam virado "alpha" ilusório (Seção 6).

---

## 2. O modelo Kronos, em duas linhas

O Kronos opera em dois estágios. Primeiro, um **tokenizador** (quantização binária esférica, BSQ) converte cada candle OHLCV em tokens discretos. Depois, um **Transformer autoregressivo** (com RoPE, RMSNorm, SwiGLU) gera os tokens futuros, que são decodificados de volta para candles. Como a geração é **estocástica** (amostragem com temperatura `T` e *nucleus* `top_p`), rodar o modelo `S` vezes produz `S` caminhos futuros — o **cone** de cenários. O modelo nunca vê preços absolutos: a entrada é normalizada (z-score por janela), então ele aprende **padrões de forma**, não níveis.

Variantes testadas: `mini` (4,1M parâmetros, contexto 2.048), `small` (24,7M), `base` (102,3M). **Spoiler:** os modelos maiores não melhoraram nada de mensurável neste problema, a um custo de tempo muito maior.

---

## 3. Dados e método

### 3.1 Dados

- **Núcleo reproduzível (este repositório):** BTC/USD, candles de 1 hora, 7.054 observações (27/ago/2025 a 17/jun/2026), cobrindo regimes de calmaria e estresse (incluindo uma queda a ~US$ 59 mil).
- **Estudo ampliado (citado, datasets próprios):** ETH e SOL horários para testes de generalização entre ativos; dados de opções da **Deribit** (IV ATM por vencimento `exp0/exp1/exp2`, *dte*) para a comparação com o mercado.

### 3.2 As features do Kronos

A partir do cone de `S=32` caminhos em cada âncora, extraímos:

- `kvol_{h}h` — **volatilidade anualizada prevista** pelo cone no horizonte `h` (média, entre os caminhos, do desvio-padrão dos log-retornos). É o sinal central.
- `coneskew_{h}h` — assimetria dos retornos terminais entre caminhos (exploratória; usada aqui como **controle direcional**).

E, como linhas de base, calculadas só com o passado:

- `trail_vol` — vol realizada *trailing* close-to-close.
- `park_vol` — vol de **Parkinson** (usa máxima/mínima; mais eficiente).

### 3.3 Métricas

- **Correlação de Spearman (ρ):** mede associação *monotônica* por postos — robusta a outliers e a não-linearidades, adequada para vol (que é assimétrica e de cauda pesada).
- **Correlação parcial:** ρ entre Kronos e a vol realizada futura **depois de remover** o que as baselines já explicam. É o número que responde "o Kronos agrega *além* do trivial?".
- **Bootstrap (IC95%):** reamostragem para estimar incerteza sem supor distribuição.
- **Vol realizada futura (alvo):** reconstruída dos próprios closes — para cada âncora, o desvio-padrão dos log-retornos das próximas `h` barras, anualizado.

Tudo é avaliado **fora da amostra** no sentido temporal (o alvo está sempre *à frente* da informação usada).

---

## 4. Resultado 1 — Sem skill direcional

Se o cone tivesse viés direcional útil, sua **assimetria** (`coneskew`) deveria prever o sinal do retorno futuro. Não prevê: ρ(coneskew → retorno) = **−0,005 / −0,019 / +0,013** em 6/12/24h — ruído puro (Figura 1D). No estudo ampliado, a previsão pontual do Kronos também empata com uma baseline de **persistência** (razão de skill ≈ 1,06; taxa de acerto direcional abaixo de 50%).

> **Leitura honesta:** a mediana/centro do cone não tem valor preditivo de direção. Qualquer uso do Kronos para "apostar no lado" é injustificado pelos dados. Isto **não** é um defeito — é o esperado para preços de ativos líquidos, próximos de um passeio aleatório no curto prazo.

![Figura 1 — painel de resultados](figures/fig1_results.png)
*Figura 1. (A) O `kvol` do Kronos acompanha o regime de vol realizada. (B) Correlação com a RV futura: Kronos ≥ baselines, e a barra verde é a parcial do Kronos sobre ambas (+0,29 a +0,31, IC95% acima de zero). (C) O sinal limpo: resíduo do Kronos vs resíduo da RV futura — sobe de forma monotônica. (D) Controle direcional: a assimetria do cone não prevê retorno (ρ ≈ 0).*

---

## 5. Resultado 2 — Skill de volatilidade, real e robusto

Aqui o Kronos entrega. Ele bate **ambas** as baselines na correlação bruta com a vol realizada futura, e — o que importa — **sobra sinal depois de controlar pelas duas**: parcial de **+0,290 / +0,288 / +0,308** (6/12/24h), com IC95% confortavelmente positivo (Figura 1B, 1C; Figura 2).

![Figura 2 — sinal incremental](figures/fig2_partial.png)
*Figura 2. "Money plot": cada eixo é um resíduo (a parte de cada variável não explicada por trailing+Parkinson). A relação positiva mostra que a informação do Kronos **além das baselines** prevê a vol realizada **além das baselines**.*

No **estudo ampliado**, esse achado **generaliza entre ativos**: agrupando BTC+ETH+SOL fora da amostra (padronizando dentro de cada ativo, sem cruzar fronteiras), a parcial sobre trailing+Parkinson é **+0,352** (IC95% [0,253; 0,439]), com gradiente BTC (0,475) > ETH (0,388) > SOL (0,198). Funciona, generaliza, e é robusto.

### 5.1 O sinal é estável, calibrado e presente em todos os regimes

Para inspeção visual fina, a Figura 4 amplia o painel 1A nas últimas 48 horas, candle a candle. Vê-se o `kvol` (Kronos) e a vol realizada acompanhando o mesmo regime — e, neste trecho de vol alta, o Kronos fica sistematicamente *acima* da realizada, o que antecipa a Figura 5A (super-dispersão no topo).

![Figura 4 — zoom 48h](figures/fig4_zoom.png)
*Figura 4. Zoom das últimas 48 horas: forecast, vol realizada e trailing candle a candle, com o preço ao fundo.*

Três verificações adicionais (Figura 5) reforçam que o sinal não é um acaso da janela:

- **Calibração de nível (5A).** O Spearman mede só **ordenação**; aqui checamos o **nível**. Na média, o `kvol` é não-enviesado (kvol = RV = 33,6%). Mas a curva de confiabilidade cruza a diagonal: nos decis baixos o Kronos subprevê de leve e, no decil mais alto, **super-dispersa** (prevê ~73%, realiza ~55%). Implicação prática: ao usar `kvol` como feature, vale **encolher a cauda alta** (winsorizar/*shrink*) — o ranking é ótimo, o nível no extremo é exagerado.
- **Estabilidade temporal (5B).** A parcial em janelas móveis de 30 dias é positiva em **98%** das 132 janelas (média +0,24), com uma única queda breve (início de 2026). O edge persiste pelos ~10 meses, não foi um lance pontual.
- **Por regime (5C).** A parcial é positiva nos três terços de volatilidade *trailing* (baixa +0,23, média +0,32, alta +0,27) — o Kronos agrega em calmaria **e** em estresse, não só num regime.

![Figura 5 — robustez](figures/fig5_robustness.png)
*Figura 5. (A) Calibração: bom ranking, leve super-dispersão no topo. (B) Estabilidade: parcial positiva em 98% das janelas móveis de 30 dias. (C) O edge aparece em todos os regimes de volatilidade.*

### 5.2 Generalização direta entre ativos (5 *majors*)

Rodamos o **mesmo** gerador de features (`kronos_features.py`, configuração idêntica) sobre **cinco** *majors* — BTC, ETH, SOL, XRP e BNB — na mesma janela (n≈7.054 cada) e comparamos a parcial diretamente (Figura 6). O resultado é o argumento de generalização mais forte do estudo: **as cinco curvas são positivas e robustas (IC95% acima de zero) em todos os horizontes**, com a mesma estrutura qualitativa do BTC (sem skill direcional, `volexp` confundida e resíduo limpo, estável no tempo). O sinal do Kronos sobre as baselines não é um artefato do BTC — reaparece em cinco ativos distintos.

| Horizonte | BTC | BNB | ETH | SOL | XRP |
|---|---|---|---|---|---|
| 6h | +0,290 | +0,228 | +0,190 | +0,187 | +0,173 |
| 12h | +0,288 | +0,265 | +0,212 | +0,217 | +0,183 |
| 24h | +0,308 | +0,319 | +0,272 | +0,244 | +0,225 |

Duas regularidades, honestas:

- **Gradiente por ativo.** BTC e BNB são os mais fortes; XRP o mais fraco; ETH e SOL no meio. No curto prazo (6h) o BTC lidera com folga (+0,29). A força é claramente **específica do ativo** — o Kronos lê uns ativos melhor que outros.
- **Perfil de horizonte.** Aqui está o padrão mais limpo: a parcial do **BTC é plana** (~0,29–0,31 em todos os horizontes), enquanto **todos os alts crescem com o horizonte** (BNB é o caso extremo: 0,23 → 0,32, cruzando o BTC em 24h). A leitura: nos alts, no curtíssimo prazo as próprias baselines (sobretudo a Parkinson) já são fortes e sobra pouco a agregar; o valor incremental do Kronos aparece mesmo é no horizonte **médio (12–24h)**. No BTC ele é uniforme, forte já no 6h.

![Figura 6 A— generalização entre 5 majors](figures/fig6_generalization_a.png)

![Figura 6 B— generalização entre 5 majors](figures/fig6_generalization_b.png)
*Figura 6. Parcial do Kronos sobre as baselines, por horizonte, em cinco majors (barras de erro = IC95% bootstrap). Todas positivas e robustas; BTC plano e forte no curto prazo, alts crescendo com o horizonte.*

> **Nota de reprodutibilidade:** a comparação é regenerada por `compare_assets.py`, que aceita quantos ativos se queira — basta apontar o dicionário `ASSETS` para os CSVs de features correspondentes.

---

## 6. Resultado 3 — As três armadilhas (e por que a metodologia importa)

Esta é a seção mais valiosa do ponto de vista educativo. Três vezes um número "espetacular" apareceu — e três vezes era artefato. O que os pegou foi sempre a mesma disciplina: **cruzar a métrica nova com uma métrica limpa de confiança.**

**(i) Estouro de normalização com janela longa.** Em dados *diários* não-estacionários, usar um *lookback* muito longo (ex.: 2.048 barras) faz o z-score misturar US$ 3 mil (2018) com US$ 65 mil (2026) → desvio-padrão gigante → a desnormalização explode (vimos o modelo "prever" US$ 189 mil). **Correção:** *lookback* moderado (400) e cadência horária.

**(ii) Confusão por subtraendo compartilhado.** Para medir o sinal "além da IV", testamos `corr(K−IV, RV−IV)` e uma captura contínua. Deram um edge enorme (~+17 pontos). Mas tanto `K−IV` quanto `RV−IV` contêm o mesmo `−IV`: subtrair a mesma variável dos dois lados cria correlação **mecânica**, que premiava "comprar vol quando a IV está barata" (reversão da IV), não o Kronos. **A pista:** a `spread_corr` (0,47) batia a correlação **bruta** (0,45), não a **parcial** (0,26). **Correção:** tornar a exposição **IV-neutra** (resíduo de K ortogonal à IV) — o edge caiu de +17 para ~+5,6, e *só* esse resíduo é honesto.

**(iii) Razão confundida pelo denominador.** A feature `volexp = kvol / trailing` parecia o sinal natural de *squeeze/thrust*. Mas `volexp` alta acontece quando o *trailing* é baixo, e depois de calmaria a vol tende a seguir baixa — então a razão reflete "1/trailing" mais do que o Kronos. Na prática ela é **não-monotônica** com a vol futura (sobe e cai; Figura 3). **Correção:** usar o **resíduo** de `kvol` sobre as baselines, que é monotônico e concentra a vol alta no quintil certo.

![Figura 3 — engenharia de feature](figures/fig3_feature.png)
*Figura 3. A razão crua (`volexp`, cinza) sobe e **cai** no quintil alto — confundida pelo nível trailing. O resíduo do `kvol` (verde) é monotônico e acerta o Q5. Lição: a feature certa é o resíduo, não a razão.*

> **Princípio geral:** quando uma métrica nova "explode" de tão boa, desconfie. Mantenha sempre, ao lado dela, uma medida limpa e conservadora (aqui, a correlação parcial). A divergência entre as duas é o detector de artefato.

---

## 7. Resultado 4 — Real, mas não negociável sozinho

O sinal sobre o **mercado de opções** existe, mas é curto e fino. Com prazo casado à IV da Deribit, a parcial `Kronos | IV` é **+0,266** (6h) e **+0,178** (12h), encolhendo para inconclusivo em 48h, onde a IV domina. Ou seja: **o Kronos compete com o mercado só no curtíssimo prazo** (4–8h), onde a superfície de opções é menos eficiente.

Mas competir em correlação não é ganhar dinheiro. Duas barreiras:

- **Prêmio de risco de variância (VRP).** A IV é sistematicamente maior que a vol realizada (base-rate de RV < IV ≈ 82–83%; VRP de −15% a −19%, e até −32% em 2h). Uma regra binária "*long* vol quando Kronos > IV" parece lucrar, mas **não bate** a estratégia boba de sempre vender vol (que colhe o VRP). O "edge" da regra binária era o VRP, não o *timing*.
- **Custos onde o sinal vive.** O edge mora em 4–8h, o que exige opções de **prazo ultracurto** — exatamente as mais caras (spread largo, *theta* agressivo, *gamma* perto do vencimento). O sinal IV-neutro residual (~+5,6 pontos de vol anualizada, ~0,13 ponto por trade em 6h) tem tudo para ser **comido pela fricção**.

> **Veredito:** o Kronos é um bom *nowcast* de volatilidade com um resíduo de informação sobre o mercado pequeno demais para uma estratégia autônoma de opções de prazo curto. **É uma feature preditiva, não uma estratégia.**

---

## 8. Configuração final recomendada do Kronos

Decidida empiricamente ao longo do estudo:

| Parâmetro | Valor | Por quê |
|---|---|---|
| Modelo | `mini` | `small`/`base` não melhoraram nada mensurável, a custo muito maior |
| *Lookback* | 400 (h1) | longos estouram a normalização em série não-estacionária |
| `sample_count` | 32 | 20 ≈ 40 ≈ 200 no ponto; 20–40 já basta |
| `T`, `top_p`, `top_k` | 1,0 / 0,9 / 0 | a largura do cone é o sinal; T=1,0 é a dispersão validada |
| Volume | "corrigido" | em CSVs da Bybit, `turnover`=base e `volume`=cotação (trocados) |
| Horizontes | 6 / 12 / 24h | o sinal limpo vive em 4–8h; 6h é o ponto ótimo |

---

## 9. Trabalhos futuros

1. **Backtest de opções de verdade.** O degrau que conscientemente não subimos: *payoff* de straddle, *delta-hedge*, *theta* e **custos/spread reais** de opções de prazo curto. Só ele decide se os ~5 pontos IV-neutros sobrevivem à fricção.
2. **Modulação de tamanho, não direção.** Em vez de uma regra binária, usar o resíduo do Kronos para **dimensionar** uma posição vendida de vol (vender mais na calmaria confirmada, aliviar no alerta). Como vimos, os alertas não correspondem a RV > IV, então isso precisa ser *testado*, não suposto.
3. **Kronos como feature em um modelo maior.** Combinar o resíduo do `kvol` com microestrutura de opções (GEX, *gamma flip*, *pin*, PCR) para prever o **próprio VRP**. É o uso que mais respeita o que medimos.
4. **Generalização e estabilidade temporal.** Reavaliar a parcial em janelas móveis e em mais ativos/timeframes; medir decaimento do sinal.
5. **Calibração distribucional.** Avaliar não só a largura do cone, mas sua **cobertura** (as bandas p10–p90 cobrem 80% do realizado?) e a utilidade da assimetria/semivol *downside* (aqui exploratórias e instáveis numericamente).
6. **Fine-tuning.** Todo o estudo usou o modelo *zero-shot*. Resta medir se *fine-tuning* em cripto melhora a parcial — ou só decora ruído.

---

## 10. Glossário

- **Volatilidade realizada (RV):** o quanto o preço *de fato* oscilou num período, medido pelo desvio-padrão dos log-retornos (geralmente anualizado). É o **alvo** que queremos prever.
- **Volatilidade implícita (IV):** a volatilidade que o mercado de **opções** está precificando para o futuro. É a "previsão de vol" do mercado.
- **Baseline:** uma referência simples e barata contra a qual o modelo precisa provar valor. Se o modelo não bate a baseline, não serve.
- **Vol *trailing*:** baseline de RV calculada com uma janela recente do passado (close-to-close). Aproveita o fato de que vol é "grudenta" (*clustering*).
- **Vol de Parkinson:** estimador de volatilidade que usa **máxima e mínima** de cada candle (não só o fechamento), portanto mais eficiente. Outra baseline.
- **Cone (de cenários):** o conjunto de caminhos futuros que o Kronos amostra. Sua **largura** é a previsão de volatilidade; sua **assimetria**, um (in)útil palpite de direção.
- **Correlação de Spearman (ρ):** mede se duas variáveis sobem/descem juntas, por **postos** (ranking). Robusta a outliers — ideal para vol.
- **Correlação parcial:** a correlação que **sobra** entre A e B depois de remover a influência de uma terceira variável C. Responde "A agrega *além* de C?".
- **Bootstrap / IC95%:** reamostrar os dados muitas vezes para estimar a incerteza de uma métrica; o IC95% é a faixa onde o valor verdadeiro provavelmente está.
- **Fora da amostra (*out-of-sample*):** avaliar o modelo em dados/momentos que ele não usou para decidir — aqui, o alvo está sempre *no futuro* da informação.
- **VRP (prêmio de risco de variância):** a tendência da IV ser **maior** que a RV (quem vende vol costuma ganhar, em média). Confunde testes de *timing* de vol.
- **Straddle / breakout:** estratégias que ganham com **movimento** (alta volatilidade), independentemente da direção.
- **Squeeze / thrust:** ideia de que períodos de baixa vol ("aperto") precedem expansões de vol ("impulso"). Motivou a feature `volexp` (que, como mostrado, precisa ser o **resíduo**, não a razão crua).
- **Subtraendo compartilhado (artefato):** quando duas quantidades têm o **mesmo termo subtraído** (ex.: `K−IV` e `RV−IV`), elas se correlacionam mecanicamente, sem relação causal real. Fonte clássica de "edge" falso.

---

## 11. Reprodutibilidade

Arquivos liberados:

- **`kronos_features.py`** — gerador autossuficiente das features (importa só a biblioteca Kronos). Configuração final embutida (Seção 8). Produz `features_kronos_<ativo>.csv`.
- **`features_kronos_btc.csv`** … **`_eth`, `_sol`, `_xrp`, `_bnb`** — os cinco conjuntos h1 (n≈7.054 cada).
- **`make_plots.py`** — reproduz as Figuras 1–5 (análise do BTC) e imprime os números do paper.
- **`compare_assets.py`** — reproduz a Figura 6 (parcial por ativo); aceita N ativos via o dicionário `ASSETS`.

Para reproduzir:

```bash
# 1) clonar o Kronos e instalar dependências
git clone https://github.com/shiyu-coder/Kronos.git && cd Kronos
pip install torch pandas numpy scipy matplotlib einops huggingface_hub tqdm

# 2) gerar as features (ou usar os CSVs liberados)
python kronos_features.py

# 3) gerar as figuras e os números
python make_plots.py

# 4) comparar ativos (BTC vs ETH, e outros que você gerar)
python compare_assets.py
```

### Limitações

Os resultados de **vol-skill, nulidade direcional, confusão de feature e generalização entre 5 majors** são reproduzíveis nos CSVs liberados (BTC, ETH, SOL, XRP, BNB h1, n≈7.054 cada). Os resultados de **comparação com a IV** vêm do estudo ampliado, com dados próprios (Deribit), aqui descritos mas não incluídos. Tudo é **descritivo/estatístico**, não um backtest com *payoff* e custos — esse é, deliberadamente, o trabalho futuro nº 1. Cinco ativos e ~10 meses fortalecem muito a generalização, mas ainda é uma janela única no tempo; o sinal varia com o ativo (gradiente BTC ≈ BNB > ETH ≈ SOL > XRP) e pode variar com o regime.

---

*Estudo conduzido de forma independente, sem afiliação com os autores do Kronos. Sem pretensão de publicação formal — o objetivo é registrar o método e os achados de forma honesta e reproduzível.*