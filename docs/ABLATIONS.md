# Ablations

Catálogo das ablações efetivamente rodadas, agrupadas pela origem do
experimento:

- **Empirical** — `eaqga.py` (CLI) e scripts locais de análise em `scripts/` e
  `empirical/`.
- **Thesis** — estudos de custo nativo/transpilação em `thesis/`.

Convenções:

- `S` = ativos, `N` = população, `T` = gerações.
- Fitness é a média do melhor fitness final no `summary-*.csv` (escala decimal,
  ~0.02). Onde o texto diz `×100`, segue a escala das tabelas do paper.
- Os resultados `Empirical` são de `S=30/40`, 10 subsets × 10 runs (salvo
  indicação). Os resultados `Thesis` são **screening**, não resultado final.
- `thesis/` e os scripts de análise em `scripts/`/`empirical/` são locais e
  não versionados. Os comandos abaixo mostram o caminho de reprodução; quando
  não há flag no CLI, isso está dito explicitamente.

---

## Empirical

### E1 — Original vendorizado com parâmetros originais

**Por quê.** Medir o segundo baseline (QGA contínuo do repo antigo) no mesmo
QUBO, sem trocar crossover nem mutação. É a referência para saber se o genoma
original ganha ou perde do EAQGA fiel.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms original \
  --sizes 30 40 --population 10 20 --subsets 10 --runs 10 \
  --preset paper --original-runs 10 --jobs 8 --save-table \
  --output outputs/plannedComparisons/E1
```

- S30 Hilbert: 0.017504 (N10) e 0.017909 (N20); Clifford: 0.017392 e 0.017728.
- S30 baseline/ours: ≈0.0220/0.0210 (N10) e ≈0.0225/0.0216 (N20); o original
  fica ~20% atrás.
- S40 Hilbert: 0.018969/0.019524 contra baseline 0.024685/0.025744 e ours
  0.023029/0.023913.
- O fitness interno do original não é comparável ao QUBO; use
  `best_fitness_bits`/`fitness_bits` para a leitura contra baseline/ours.

### E2 — Crossover EA no indivíduo original

**Por quê.** Manter o genoma, a mutação e o orçamento do original, trocando
**só** o crossover `vertical` pelo crossover de correlação do EAQGA. Isola o
efeito do crossover.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms original \
  --sizes 30 40 --population 10 20 --subsets 10 --runs 10 \
  --preset paper --original-runs 10 --jobs 8 --save-table \
  --original-crossover-selection ea --original-forest-shape star \
  --output outputs/plannedComparisons/E2
```

- S30 Hilbert: E1 0.017504/0.017909 → E2 0.017699/0.018712 (N20, +4,5%).
- S30 Clifford: E1 0.017392/0.017728 → E2 0.017731/0.018892 (N20, +6,6%).
- S40 Clifford: E1 0.018955/0.019619 → E2 0.019768/0.020987 (N20, +7,0%).
- S40 com 3Q desligado: E1 0.018938/0.019432 → E2 0.019303/0.020587; ainda
  abaixo do baseline (≈0.0247/0.0257) e do ours (≈0.0230/0.0239).

### E3 — Bias (`p_a` e camada `H T^k H`)

**Por quê.** Medir quanto o puxão para o bitstring do melhor pai ajuda a
explotação. No baseline o controle é `p_a`; no ours, a camada discreta
`H T^k H` aplicada antes/depois dos CNOTs.

**Como reproduzir.**

```bash
# baseline: p_a em {0.80, 0.90, 0.95, 0.99}
.venv/bin/python eaqga.py --algorithms baseline --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 --p-a 0.95

# ours: bias layer em {none,pre,post,both}
.venv/bin/python eaqga.py --algorithms ours --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 --bias-layer post
```

- Baseline `p_a`: 0.80 = 0.020101; 0.90 = 0.021120; 0.95 = 0.021184
  (melhor); 0.99 = 0.018965.
- Ours bias: none = 0.020439; pre = 0.020656; post = 0.020678 (melhor);
  both = 0.020126.
- `post` fica ~2,4% atrás do baseline `p_a=0.95` (0.020678 vs 0.021184);
  `both` restringe demais a exploração e piora.
- Custo: `H T^3 H` = 5 portas 1Q/qubit e `H T H` = 3; média ~4 por camada,
  ~8 com `pre+post`, contra 1 `RY` do baseline.

### H^S — camada inicial × camada por geração

**Por quê.** Testar se o `H^S` ajuda a exploração ou atrapalha a consolidação.
O paper usa `H` só na população inicial; a variante fixa aplica em todas as
gerações.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms ours --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --initial-h --no-fixed-h        # H só na geração 0
  # --no-initial-h --fixed-h     # H só nas gerações
  # --no-initial-h --no-fixed-h  # sem H em nenhuma geração
```

- `initial_h=True, fixed_h=False`: +0.052 (subset 0) e +0.087 (subset 1),
  ×100, em 9/10 seeds; preserva o melhor inicial.
- Sem `H` em nenhuma geração: +0.062/+0.072, ×100, em 8–9/10 seeds; o melhor
  inicial é menor.
- `initial_h=False, fixed_h=True`: neutro.
- `H` por geração foi descartado: deixa os controles em `|+>` e os CNOTs sem
  efeito na marginal `Z` (TVD(PATH com CNOT, PATH sem CNOT) = 0.00000).

### Mutação (`p_mut`, adaptativa e `min_changes`)

**Por quê.** A diversidade já é alta; a hipótese é que menos perturbação
consolida melhor. Também medimos a mutação adaptativa do FbQGA.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms ours --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --mutation-rate 0.10 --mutation-min-changes 1
  # --adaptive-mutation para a variante do FbQGA
```

- `p_mut=0.10` é o default do preset; valores maiores que 0.10 pioraram.
- Sem mutação (`p_mut=0`): uniform 0.018339; one-point 0.017898 — bem abaixo
  dos ~0.0204 com `p_mut=0.10`.
- `--adaptive-mutation` do FbQGA não superou o `p_mut` fixo.
- A mutação é por substituição de portas 1Q (CNOTs intocados) e
  `min_changes=1` evita filhos idênticos.

### Crossover 1Q (`uniform`, `one_point`, `none`)

**Por quê.** O crossover uniforme gene a gene pode quebrar combinações boas.
Testamos um ponto, sem crossover (elite) e sem crossover com pai sorteado.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms ours --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --crossover uniform        # ou one_point, none, none_random
```

- `uniform` + mutação 0.10: 0.020439 (melhor célula do screening).
- `one_point` + mutação 0.10: 0.020080.
- `none` (elite) + mutação 0.10: 0.019905; `none_random`: 0.020083.
- Sem mutação todas as variantes caem (0.017898–0.018339); o crossover sozinho
  não consolida.

### H1 — Métrica de seleção (`best` × `mean` × `median`)

**Por quê.** O `ours` ranqueia pelo melhor shot entre 50, o que tem viés de
máximo. A hipótese é que média/mediana melhorariam a explotação. Valores desta
entrada estão em fitness ×100.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms ours --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --selection-metric best        # ou mean, median
```

- `best`: best final 2.0439, avg 1.765, generation_best 1.964, entropia 0.748.
- `mean`: 2.013 (−1,5%), avg 1.518 (−14%), generation_best 1.822, entropia
  0.644.
- `median`: 2.020 (−1,2%), avg 1.519, generation_best 1.823, entropia 0.652.
- Conclusão: média/mediana não melhoraram o best e pioraram avg/diversidade;
  `best` continua o default.

### Floresta (`PATH` × `STAR` × `BOUNDED`)

**Por quê.** A topologia muda a profundidade do circuito e quais qubits são
correlacionados. O híbrido usa `PATH` com `d_max=2`; o baseline usa `STAR` fiel
ao paper. `BOUNDED` era a opção geral.

**Como reproduzir.**

```bash
# baseline/E2: topologia do original
.venv/bin/python eaqga.py --algorithms original --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --original-crossover-selection ea --original-forest-shape path
```

- `PATH` com `max_degree=2` mantém o híbrido em ≤2 camadas de CNOT.
- `STAR` no híbrido piorou o fitness e aumentou as camadas.
- O baseline usa `STAR` para reproduzir o paper; `PATH` entra como
  sensibilidade no E2.
- `BOUNDED` não foi rodado: o enum existe, mas não há flag/experimento que o
  selecione.

### 3Q desligado no original (`door_type=4`)

**Por quê.** Isolar o efeito das portas de 3 qubits do genoma original, mantendo
1Q + CNOT/SWAP. É a ablação que usa o ajuste local do vendor.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms original --preset paper \
  --sizes 40 --population 10 20 --subsets 10 --runs 5 \
  --original-door-type 4 --save-table \
  --output outputs/plannedComparisons/ABL-S40/3q
```

- S40 E1 vertical: 3Q ligado 0.018969/0.019524; 3Q desligado
  0.018938/0.019432 — diferença desprezível.
- S40 E2 EA com 3Q desligado: 0.019303/0.020587.
- Tirar 3Q reduz portas, mas não fecha o gap para o baseline
  (≈0.0247/0.0257) nem para o ours (≈0.0230/0.0239).
- A variante é reproduzível pelo CLI porque `door_type=4` foi adicionado ao
  vendor `original/`.

### Gate set do original (`Hilbert` × `Clifford`)

**Por quê.** Separar efeito de fitness do conjunto de portas. O Hilbert inclui
`T/T†`; o Clifford para em `S/S†`.

**Como reproduzir.**

```bash
.venv/bin/python eaqga.py --algorithms original --preset paper \
  --sizes 30 --population 10 20 --subsets 10 --runs 10 \
  --original-door-type 2      # 1 = Clifford; 2 = Hilbert
```

- S30 E1: Hilbert 0.017504/0.017909; Clifford 0.017392/0.017728.
- S30 E2: Hilbert 0.017699/0.018712; Clifford 0.017731/0.018892.
- Em fitness, a diferença é pequena; o gate set não resgata o original.
- O custo nativo é outra história: em Clifford+T, uma `RY` custa ~127 `T` e
  uma sequência discreta custa 0–1 `T` (ver `Thesis`).

### Profundidade do genoma (`num_columns`)

**Por quê.** `num_columns=2` é uma aproximação rasa de uma unitária 1Q. Mais
colunas aumentam a expressividade, mas também o espaço de busca e a
profundidade.

**Como reproduzir.** Não há flag no CLI. A reprodução exige editar
`Protocol.num_columns` ou usar o script local
`empirical/paper_ablation/paper_ablation.py` (não versionado).

- `num_columns=2` é o default e o melhor valor testado.
- `num_columns=3` e `4` pioraram o fitness.
- Mais colunas aumentam profundidade e espaço de busca; a diversidade já era
  alta (entropia ~0.74), então não faltava exploração.
- `num_columns=1` ainda não foi rodado no protocolo versionado.

---

## Thesis

> Estudos de custo nativo em `thesis/` (local, não versionado). São screening:
> 3 pares no subset 0 ou 1 par, não 10 subsets × 10 runs.

### Microbenchmarks 1Q — `RY` × portas discretas

**Por quê.** Antes de medir circuitos completos, isolar a decomposição de
`RY(θ)` e de sequências `H/S/T` nos dois regimes (NISQ e Clifford+T).

**Como reproduzir.**

```bash
.venv/bin/python thesis/microbenchmarks.py --qubits 3
```

- NISQ (`nisq-full`): `RY(p95)` = 4 ops/profundidade 4; `H T H` = 5/5; `T` = 1/1.
- NISQ, 3 qubits: `RY×3` = 12 ops/4; `discreto×3` = 5/3; com CX, 14/6 contra 7/5.
- Clifford+T: `RY(p95)` = 332 ops e 127 `T`; `T` e `H T H` = 1 `T`;
  `RY×3` = 255 `T` contra `discreto×3` = 1 `T`.
- Leitura: em NISQ a `RY` vira ~4 portas (não é catastrófica); em Clifford+T
  ela custa ~127 `T`, e a sequência discreta é ordens de magnitude mais barata.

### Theta × precisão × custo

**Por quê.** Testar se o custo é proporcional a `theta` ou ao número de bits de
precisão. A resposta muda a narrativa: “ângulo contínuo é caro” não vale em
NISQ, mas vale em Clifford+T.

**Como reproduzir.**

```bash
.venv/bin/python thesis/theta_ablation.py --output thesis/outputs
```

- NISQ concreto, ângulo genérico: 4 operações, profundidade 4, 73,26 ns, erro
  de porta 1,86e-4; constante para `0 < theta < 2π`.
- Clifford+T direto (`epsilon=1e-4`): genérico 41,2 `T` (38–43); `kπ/2` = 0;
  `kπ/4` ímpar = 1; `kπ/8` ímpar = 43.
- `T-count ≈ 3,1–3,3 · log2(1/epsilon)` (R² 0,9945/0,9984); ir de `1e-4` para
  `1e-8` adiciona ~46 `T`.
- `approximation_degree < 0,95` colapsa para a identidade (~2,2% de erro);
  arredondar `theta` em casas decimais não muda o custo, a menos que atinja um
  ângulo especial.

### Circuitos completos — NISQ

**Por quê.** Medir o custo transpilado dos circuitos completos, não só de uma
porta. Compara baseline (RY), ours e original (E2 EA) no mesmo alvo.

**Como reproduzir.**

```bash
.venv/bin/python thesis/full_circuits.py \
  --runs-csv <runs-*.csv> --pairs 3 \
  --targets nisq-full nisq-linear
```

- `nisq-full`: baseline 5,7 de profundidade / 105,7 1Q / 4,0 2Q; ours 10,3 /
  136,7 / 2,3; original E2 EA 59,7 / 232,3 / 100,0.
- `nisq-linear`: baseline 34,0 / 86,0 2Q; ours 39,3 / 55,7; original 337,0 /
  961,3.
- E1 original vertical: `nisq-full` 46,0 / 93,0 2Q; `nisq-linear` 333,7 /
  989,7 2Q.
- Com coupling linear, o ours fica perto do baseline em profundidade e usa menos
  2Q; o E2 EA não reduz o custo transpilado em relação ao E1.

### Circuitos completos — Clifford+T

**Por quê.** Medir o custo no regime discreto/fault-tolerant, onde o argumento
de `T-count` é o mais forte.

**Como reproduzir.**

```bash
.venv/bin/python thesis/full_circuits.py \
  --runs-csv <runs-*.csv> --pairs 1 \
  --targets clifford-full clifford-linear
```

- `clifford-full`: baseline 2794 `T` / 127 `T-depth`; ours 36/2; original
  E2 EA 84/16.
- `clifford-linear`: baseline 2794/127; ours 36/3; original 84/27.
- Profundidade: baseline 334/391; ours 11/50; original 54/271.
- É o argumento mais forte a favor das portas discretas, mas vale **somente**
  para o regime Clifford+T; não é uma afirmação sobre NISQ.

### Ruído e readout (NISQ concreto)

**Por quê.** Verificar se a vantagem de profundidade sobrevive a um backend
concreto com duração, erro de porta e readout. É um screening de 1 par, não
resultado final.

**Como reproduzir.**

```bash
.venv/bin/python thesis/full_circuits.py \
  --runs-csv <runs-*.csv> --pairs 1 \
  --targets nisq-backend-linear --noise --noise-shots 200
```

- Baseline: profundidade 119, 379 1Q, 196 2Q, 27.261 ns, erro estimado 0,370;
  queda de fitness com ruído 0,17%.
- Ours: profundidade 87, 249 1Q, 64 2Q, 16.366 ns, erro 0,139; queda 14,1%.
- Original: profundidade 475, 1.713 1Q, 864 2Q, 101.062 ns, erro 0,862;
  queda 12,0%.
- Readout igual (0,0678) para os três; com 1 par, a queda maior do ours/original
  pede confirmação em mais subsets antes de virar conclusão.
