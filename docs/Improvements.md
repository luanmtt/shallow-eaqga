# Improvements — diagnóstico e plano de explotação

> Documento de trabalho.
>
> Objetivo: registrar o diagnóstico atual do híbrido, separar exploração de
> explotação e priorizar experimentos que possam fechar o gap para o baseline
> EAQGA.
>
> **Nomenclatura:** H1–H6 são experimentos do híbrido. E1–E4 ficam reservados
> ao `docs/history/PLANO.md` e ao `thesis/` (original, crossover EA, bias e
> transpilação).

---

## 1. Resumo executivo

O problema atual **não é exploração**. A população do `ours` permanece diversa,
mas o melhor indivíduo não é consolidado pela população. O padrão é de
**explotação falhando**: o `best` é um outlier e o `avg`/`generation_best` não
acompanham.

Ordem sugerida:

1. **Seleção pela média/mediana dos shots** (não pelo melhor shot).
2. **Camada 1Q depois dos CNOTs** (ou genoma dividido antes/depois).
3. **Elite injection / Lamarckiano** e/ou elite intacto.
4. **Crossover menos destrutivo**.
5. **Genoma mais simples** (`num_columns=1`, `p_mut` menor).
6. **Comparação direta 1Q × RY**, controlando o encoding.

Os itens 1 e 2 são os de maior relação impacto/custo.

---

## 2. O que está sendo comparado (baseline × ours)

Essa é a parte que precisa ficar explícita, porque “os dois reconstroem a
floresta” é verdade, mas a simetria termina aí.

### 2.1 O que os dois fazem igual

A cada geração, os dois:

1. selecionam os **dois melhores bitstrings** da geração;
2. reconstroem a **floresta de CNOTs** a partir desses bitstrings e do
   `coupling`;
3. medem os filhos e atualizam o melhor global.

Ou seja: **a floresta não é persistida em nenhum dos dois**. Ela é reconstruída
a cada geração a partir dos bits dos pais.

### 2.2 Onde os dois diferem

| camada | baseline (EAQGA fiel) | ours (híbrido) |
|---|---|---|
| Floresta de CNOTs | reconstruída dos top-2 bits | reconstruída dos top-2 bits |
| Camada 1Q | **reconstruída dos bits** do melhor pai via `RY`/`X` | **genoma herdado** (H/S/T/X/...) + crossover + mutação |
| Persistência | só bitstrings | genoma 1Q **e** bitstrings |
| Elite | volta a ser codificado no circuito a cada geração | o bitstring elite só entra na floresta; não re-encoda as marginais 1Q |

O baseline tem uma vantagem de **credit assignment**: o bitstring que deu bom
fitness é usado diretamente para construir a camada 1Q da próxima geração
(`RY` com `p_a=0.95`, `X` nos alvos negativos). O `ours` tem um genoma que foi
selecionado por um circuito anterior; não há garantia de que ele represente as
marginais do bitstring elite. O elite influencia a floresta, mas não
necessariamente as portas 1Q.

### 2.3 “O genoma não é reconstruído a partir do melhor bitstring”

Isso não quer dizer que a floresta não é reconstruída. Ela é. Quer dizer que a
**camada 1Q** do `ours` não é reconstruída a partir do melhor bitstring:
ela é herdada e sofre crossover/mutação. No baseline, a camada 1Q é
reconstruída a cada geração a partir do melhor pai.

Consequência: se o melhor bitstring foi um “shot sortudo” cujo genoma não
codifica aquele viés, o `ours` pode não reproduzi-lo. O baseline sempre tenta
reproduzir os bits do melhor pai.

### 2.4 O objetivo “1Q × RY” está confundido

O objetivo científico é testar se um genoma de portas 1Q consegue ser melhor
que a codificação `RY` do paper. Hoje a comparação **não é direta**, porque
muda mais de uma coisa:

- muda o conjunto de portas (`RY` contínuo × `H/S/T` discretos);
- muda o mecanismo de codificação (reconstrução dos bits × genoma herdado);
- muda a persistência (não há genoma no baseline; há no ours).

Portanto, o gap atual não prova que “portas 1Q são piores que `RY`”. Ele mostra
que **este genoma, com este encoding e estes operadores, explota pior**.

Portas 1Q são universais: `H + S + T` geram qualquer unitária de 1 qubit. Não
há limitação física. Há, porém, limitações práticas:

- com `num_columns=2`, o genoma é uma **aproximação rasa** de uma rotação
  arbitrária; `RY(θ)` contínuo pode precisar de mais portas discretas;
- a camada `H^S` fixa e os CNOTs alteram o significado das portas 1Q;
- o genoma é evoluído por crossover/mutação, então o problema é também de
  **busca/credit assignment**, não só de expressividade.

Para responder à pergunta “1Q × RY”, vale um experimento separado que mantenha
o encoding fixo e varie só a camada 1Q (ver H6).

---

## 3. Evidência de que explotação é o gargalo

Dados de `outputs/paper-ours50-10runs` (S=30, N=10, T=20, 1 subset × 10 runs):

| métrica (geração 20) | baseline | ours |
|---|---:|---:|
| `best` (best-so-far) | 2.226 | 2.092 |
| `generation_best` | 2.226 | ~1.96 |
| `avg` da população | 2.097 | ~1.76 |
| `unique_bits` | — | 10/10 |
| `bit_entropy` | — | ~0.74 |
| `mean_hamming` | — | ~0.39 |

Leitura:

- diversidade alta o tempo todo; exploração não está faltando;
- `best - avg` grande no ours (~0.33) e pequeno no baseline (~0.13);
- o melhor do ours não é reproduzido na geração seguinte
  (`generation_best` ~1.96 << `best` 2.09);
- o baseline sobe a população inteira junto.

Ablações que já falharam em fechar o gap:

- mais colunas (3, 4) pioraram;
- `p_mut` > 0.10 piorou;
- STAR piorou e aumentou camadas;
- mutação adaptativa do FbQGA não ajudou;
- `H^S` inicial ajuda só no começo; `H^S` por geração atrapalha.

Todas são alavancas de **exploração**. O que falta é consolidar.

---

## 4. Sobre shots: melhor, média ou mediana?

Hoje o `ours` ranqueia por `evaluation.best_fitness`, isto é, o **melhor shot
entre 50**. Isso tem viés de máximo: com 50 amostras, o máximo é otimista,
principalmente quando o fitness tem ruído. O baseline usa 1 shot, então não tem
esse viés — mas tem alta variância.

Opções:

| critério | vantagem | desvantagem |
|---|---|---|
| `best` (atual) | segue o paper; fácil de reportar | viés de “melhor de 50”; favorece outliers |
| `mean` | estimador não viesado do fitness esperado | ainda ruidoso; sensível a caudas |
| `median` | robusto a outliers e caudas | menos eficiente se a distribuição for simétrica; ainda ruidoso com poucos shots |
| reduzir shots (1, 10) | reduz o viés de máximo; comparação mais justa com o paper | aumenta a variância da seleção |

Recomendação: **separar seleção de relatório**.

- `selection_score`: `mean` ou `median` dos shots; é o que ranqueia e escolhe
  pais.
- `reported_fitness`: `best_fitness` observado, para comparar com o paper.

Assim o `best` reportado continua comparável, mas a seleção não é dominada por
um shot sortudo.

A mediana dos shots precisa ser calculada a partir de `Evaluation.counts` e
`fitness_by_state` (mediana ponderada); hoje `Evaluation` só tem `mean`, `std`
e `best`. Adicionar `median`/quantis é uma mudança pequena.

Matriz mínima:

| eixo | valores |
|---|---|
| `selection_metric` | `best`, `mean`, `median` |
| `shots` | `1`, `10`, `50` |

Não é preciso rodar todas as combinações de imediato. Screening: 1 subset ×
5–10 runs; confirmação: 10 subsets × 10 runs.

---

## 5. Experimentos priorizados

### H1 — Seleção por média/mediana (prioridade máxima)

**Pergunta:** o outlier de melhor-shot está impedindo a explotação?

**Mudança:** ranquear por `evaluation.mean` ou mediana; manter `best_fitness`
para relatório. Adicionar `selection_metric` ao `HybridConfig` e ao CLI.

**Configuração:** S=30, N=10, T=20, 10 subsets × 10 runs, 50 shots,
`--no-fixed-h`.

**Métricas:** melhor fitness final, `best - avg`, `generation_best`, vitórias
pareadas contra baseline, diversidade.

**Critério de sucesso:** reduzir o gap `best - avg` e/ou ganhar do baseline
em >50% das runs pareadas.

### H2 — Camada 1Q depois dos CNOTs

**Pergunta:** os CNOTs estão apagando a marginal dos alvos?

**Variantes:**

- A: `H^S → genome_pre → CNOT → measure` (atual);
- B: `H^S → genome_pre → CNOT → genome_post → measure`;
- C: `H^S → CNOT → genome → measure` (só depois);
- D: metade das colunas antes, metade depois.

**Configuração:** S=30, N=10, T=20, 10 subsets × 10 runs, 50 shots,
`--no-fixed-h`, seleção `mean` se H1 funcionar.

**Métricas:** fitness, gap `best - avg`, `generation_best`, portas/camadas.

**Hipótese:** a camada pós-CNOT consegue corrigir a marginal dos alvos e
aumentar a explotação sem destruir o entrelaçamento.

### H3 — Elite injection / Lamarckiano

**Pergunta:** o genoma herdado consegue representar o bitstring elite?

**Variantes:**

- permitir **1 elite intacto** por geração (sem crossover/mutação);
- construir um genoma de referência a partir do melhor bitstring e injetar
  `k` filhos mutados dele;
- reparo lamarckiano: após medir o melhor, ajustar parte do genoma para
  favorecer os bits observados.

**Cuidado:** o paper não copia pais intactos; isso é uma mudança de algoritmo,
não uma reprodução. Comparar como ablação.

### H4 — Crossover menos destrutivo

**Pergunta:** o crossover uniforme gene a gene quebra combinações boas?

**Variantes:**

- preservar o genoma do melhor pai (ou `mix` menor que 0.5);
- crossover por coluna;
- crossover de um ponto;
- `min_changes=1` vs `0` para alguns filhos.

**Métrica:** fitness e `best - avg`.

### H5 — Genoma mais simples / menos mutação

**Pergunta:** a diversidade já é alta; menos perturbação consolida melhor?

**Variantes:**

- `num_columns=1`;
- `p_mut` em `0.02`, `0.05`, `0` (com `min_changes=0`);
- mutação só em qubits que não são alvo de CNOT.

### H6 — Comparação direta 1Q × RY

**Pergunta:** o gap é do conjunto de portas ou do encoding evoluído?

**Desenho:** manter a floresta e o resto iguais; variar só a camada 1Q:

1. **RY paper:** `RY`/`X` reconstruídos dos bits do melhor pai;
2. **1Q re-encodado:** a mesma intenção, mas com portas 1Q (`H/S/T/X`) e
   número de colunas suficiente;
3. **1Q evoluído:** o `ours` atual.

Se (2) empata com (1) e (3) perde, o problema é o **genoma evoluído**, não as
portas 1Q. Se (2) também perde, a limitação é de **expressividade/encoding**
(número de colunas, referência `H^S`, alvos de CNOT).

### H6.1 — Experimento que realmente testa a tese

A tese não é que o circuito de portas 1Q deve reproduzir a unitária
`RY(θ)`. A tese é que, para o QUBO, uma sequência curta de portas discretas
pode encontrar uma distribuição/solução melhor sob um custo de implementação
menor ou comparável. Portanto, a comparação deve ser feita no nível do
fitness e do custo nativo, e não apenas contando `RY` antes da compilação.

Separar a hipótese em três ablações:

| Variante | Camada 1Q | Objetivo |
|---|---|---|
| A | `RY(θ)` contínua | referência expressiva |
| B | mesma posição e mesmo número de colunas, `H/S/T/X` | testar expressividade discreta |
| C | sequência sintetizada de `RY(θ)` em Clifford+T | testar custo de transpilação |

As variantes A e B devem usar o mesmo esqueleto de CNOTs, o mesmo número de
avaliações, shots, seeds e operadores evolutivos. Na B, o número de colunas é
fixado — não se deve dar ao genoma uma profundidade maior e depois atribuir o
ganho apenas ao conjunto discreto de portas.

#### Protocolo de transpilação

Para cada melhor circuito e, idealmente, para todos os indivíduos avaliados:

1. preservar uma cópia lógica do circuito antes da compilação;
2. transpilar A, B e C para o mesmo `Target`/`basis_gates`, `coupling_map`,
   nível de otimização e `seed_transpiler`;
3. contar as operações depois da otimização, separando portas 1Q, portas 2Q,
   `T`/`Tdg`, profundidade 1Q e profundidade total;
4. avaliar o circuito lógico e o circuito transpilado com o mesmo backend e o
   mesmo número de shots;
5. registrar também a distribuição de bitstrings, não somente o melhor shot.

O `Target` deve representar o regime que a tese quer estudar:

- para NISQ, usar o alvo de um backend realista, por exemplo
  `sx/rz/x` + a porta 2Q nativa;
- para fault-tolerant/discreto, usar um alvo Clifford+T e fixar uma tolerância
  `ε` de síntese. Nesse caso, `T-count` é mais informativo que a contagem bruta
  de portas 1Q;
- não misturar os dois regimes na mesma tabela principal. Uma sequência curta
  em Clifford+T pode ser boa no modelo fault-tolerant e ruim em um backend NISQ.

Na variante C, os ângulos da camada A são sintetizados para Clifford+T com a
mesma tolerância `ε`. C é um controle de quanto custa compilar a referência
contínua; não é uma quarta busca nem uma exigência de que B produza a mesma
unitária. A comparação científica principal é A versus B no QUBO, enquanto A
versus C mede o overhead de transpilação da representação contínua.

#### Métricas

Para cada variante, medir:

- fitness do QUBO;
- erro entre a distribuição produzida e a distribuição-alvo, quando houver
  uma distribuição-alvo explícita;
- número de portas 1Q;
- `T-count` (`T` + `Tdg`);
- profundidade 1Q;
- profundidade total;
- erro estimado após transpilar para o mesmo backend;
- custo de execução, se houver modelo de duração, erro por porta ou shots.

Reportar também a fronteira de Pareto entre fitness e custo. Uma variante B
não precisa vencer A em fitness absoluto para apoiar a tese: ela pode ser
preferível se atingir fitness estatisticamente equivalente com menor
`T-count`, profundidade ou erro estimado. O resultado deve ser apresentado
separadamente por regime e com comparação pareada por `(subset, run)`.

---

## 6. Métricas e critérios de aceitação

Para cada experimento, reportar:

- `best_fitness` final (média sobre subsets/runs);
- Δ% vs baseline, pareado por `(subset, run)`;
- vitórias/empates/derrotas;
- `generation_best` e `avg` da população;
- `best - avg` (gap de explotação);
- `unique_bits`, `bit_entropy`, `mean_hamming` (exploração);
- portas 1Q, CNOTs e camadas (custo);
- teste pareado (Wilcoxon ou bootstrap) antes de declarar vitória.

Critério prático de virada: reduzir o gap para o baseline para **<1%** com
10 subsets × 10 runs, e manter o `best - avg` próximo do baseline.

---

## 7. Ordem de execução sugerida

1. H1 com `mean` e `median` em 50 shots (screening 1 subset × 10 runs).
2. Se H1 melhorar, H2 (pós-CNOT) com `mean`.
3. H3/H4 no melhor de H1+H2.
4. H5 como ajuste fino.
5. H6 para responder à pergunta científica “1Q × RY”.

Cada rodada de 100 runs leva ~2,5 min com 8 jobs. O gargalo é a quantidade de
configurações, não o custo de uma rodada.

---

## 8. Decisões pendentes

- [ ] `selection_score` deve ser `mean`, `median` ou ambos?
- [ ] O `best_fitness` reportado continua sendo o melhor shot ou passa a ser
      o fitness do bitstring escolhido pela seleção?
- [ ] Quantos shots no protocolo final: 1 (paper), 10 ou 50?
- [ ] Elite intacto é aceitável para a comparação ou muda demais o algoritmo?
- [ ] A camada 1Q pós-CNOT conta no mesmo orçamento de profundidade?
- [ ] H6 usa quantas colunas para a codificação 1Q “justa”?

---

## 9. Resultado do H1 (pré-commit)

Implementação feita: `SelectionMetric` (`best`, `mean`, `median`), campo em
`HybridConfig`, flag `--selection-metric`, `Evaluation.median` ponderada e
`HybridIndividual.selection_score`. O `fitness` reportado continua sendo o
melhor shot; a seleção usa `selection_score`.

Teste: S=30, N=10, T=20, 10 subsets × 10 runs, 50 shots, `--no-fixed-h`.

| seleção | best final | avg g20 | generation_best g20 | entropy g20 |
|---|---:|---:|---:|---:|
| `best` | **2.0439** | 1.765 | 1.964 | 0.748 |
| `mean` | 2.013 | 1.518 | 1.822 | 0.644 |
| `median` | 2.020 | 1.519 | 1.823 | 0.652 |

Leitura: `mean`/`median` **não melhoraram** o best final e pioraram o avg e a
diversidade. A seleção por média/mediana favorece indivíduos com distribuição
mais estável (baixa variância), mas perde a cauda alta que o `best` encontra.
Isso sugere que o outlier do `best` não é só ruído: pode ser um estado de
fitness alto real. O próximo passo é o H2 (camada 1Q pós-CNOT), não insistir
em média/mediana.

---

## 10. Resultado da bias layer fixa (`H T^k H`)

Implementação: `BiasLayer` (`none`, `pre`, `post`, `both`) em
`HybridConfig`; a camada é construída a partir do top-1 pai (`first.bits`),
não entra no genoma e não sofre mutação. Sequência: `H T^3 H` para bit 1
(P(1)≈0.854) e `H T H` para bit 0 (P(1)≈0.146).

Teste: S=30, N=10, T=20, 10 subsets × 10 runs, 50 shots, `--no-fixed-h`,
seleção `best`.

| bias | best final | Δ vs baseline |
|---|---:|---:|
| nenhum | 2.0439 | −3.52% |
| `pre` | 2.071 | **−2.49%** |
| `post` | 2.072 | **−2.39%** |
| `both` | 2.014 | −4.99% |
| baseline | 2.1184 | — |

Leitura: `pre`/`post` melhoram ~1,3% o best do `ours`, mas ainda ficam ~2,4%
atrás do baseline. `both` piora: a camada dupla restringe demais a exploração.
`post` é ligeiramente melhor que `pre`, consistente com o fato de que o CNOT
sobrescreve a marginal dos alvos; o `pre` ainda ajuda porque os controles
mantêm o viés e o genoma pode não desfazê-lo completamente.

### Custo de profundidade

A sequência discreta não é barata:

- `H T^3 H` = **5 portas 1Q** por qubit (bit 1);
- `H T H` = **3 portas 1Q** por qubit (bit 0);
- média ≈ 4 portas 1Q por qubit por camada;
- `pre + post` ≈ 8 portas 1Q por qubit.

O baseline usa **1 `RY` por qubit** (mais `X` nos alvos N). Ou seja, a bias
layer fixa troca 1 porta por ~4–5 e adiciona ~4–5 de profundidade 1Q. No
simulador isso melhorou 1,3%; em hardware, o aumento de erro e profundidade
provavelmente anula a vantagem. Essa é exatamente a comparação que o H6
(transpilação/custo nativo) precisa medir.

Conclusão provisória: a ideia funciona no simulador, mas é cara. O próximo
teste deve ser uma versão mais barata (menos camadas, sequência mais curta) ou
o elite repair determinístico (`I`/`X`), que usa 1 porta por qubit.
