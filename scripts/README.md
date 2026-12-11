# Scripts auxiliares

`night_sim.sh` veio do repositório QGA antigo, mas é genérico: inicia (ou
acompanha) um comando, espera o fim e pode desligar o PC. Serve para o
`eaqga.py` via `-- <comando>`.

Os scripts de análise locais (não versionados) são utilitários de
análise/relatório e não fazem parte do protocolo principal. Cada um traz o uso no
topo do arquivo; rode `python scripts/<nome>.py --help` para ver as flags.

Exemplo para o E1-S40 noturno:

```bash
./scripts/night_sim.sh -t 6h --no-poweroff -- \
  .venv/bin/python eaqga.py --preset paper \
  --sizes 40 --population 10 20 --subsets 10 --runs 5 \
  --algorithms baseline ours original --original-runs 5 \
  --shots-original 20 --no-fixed-h --jobs 6 \
  --save-table --output outputs/plannedComparisons/E1-S40
```

Use `--poweroff` no lugar de `--no-poweroff` se quiser desligar ao terminar.

## Watchdog nativo

O watchdog de tarefas agora é uma feature do `eaqga.py`:

```bash
.venv/bin/python eaqga.py ... --task-timeout 900 --task-retries 3
```

Cada tarefa roda em subprocesso isolado; no timeout, o grupo é morto e a
tarefa é retentada. Depois de `--task-retries` falhas, ela é abandonada e
listada em `watchdog-failures-*.txt`. `--task-timeout 0` desliga.

Não há mais supervisor externo: os antigos scripts `resume_*` e
`run_original_task.py` foram removidos. A fonte da verdade é o watchdog nativo
do `eaqga.py`.

## Controle de subsets

O sorteio dos subsets agora é independente das seeds das runs:

```bash
--subset-seed 7          # troca as carteiras; as runs continuam com seed 0
--exclude-subsets 40:8   # remove o subset 8 só em S=40
--exclude-subsets 8,9    # remove em todos os tamanhos
```

O índice original do subset é preservado no `runs-*.csv`, então a comparação
pareada continua válida para os subsets que sobraram. Toda execução grava
`subsets-*.csv` com os tickers de cada subset.

Para não gastar um timeout por run de um subset condenado:

```bash
--subset-failures 2
```

Depois de 2 tarefas abandonadas no mesmo `(S, N, algoritmo, subset)`, as
tarefas restantes desse subset são descartadas e listadas em
`watchdog-subset-skips-*.txt`. Exige `--task-timeout > 0`; `0` desliga.

## Crossover EA no indivíduo original (E2)

O adapter aceita `crossover_selection="ea"`: a floresta de CNOTs do EAQGA é
mapeada nas últimas colunas do genoma original, com o mesmo `num_portas`
(6 por default). Mutação, seleção e elitismo continuam do original.

```bash
.venv/bin/python eaqga.py --preset paper \
  --sizes 30 --population 10 --subsets 10 --runs 10 \
  --algorithms original --original-runs 10 --generations 20 --no-fixed-h \
  --original-crossover-selection ea --original-forest-shape star \
  --jobs 8 --task-timeout 1800 --task-retries 3 --subset-failures 2
```

`--original-forest-shape path` usa a variante de profundidade 2. O CSV de runs
registra `original_crossover_selection` e `original_forest_shape`.

### Guardas de repetição e de custo

O watchdog não repete mais a mesma seed: cada tentativa usa
`seed + (tentativa − 1) × 1.000.003`, para trocar o circuito em vez de
recolidir com o mesmo MPS caro. As tentativas ficam registradas em
`watchdog-retries-*.txt`.

Dois circuit breakers por `(S, N, algoritmo, subset)`:

| flag | gatilho | efeito |
|---|---|---|
| `--subset-failures N` | N tarefas abandonadas | descarta o resto do subset |
| `--subset-budget S` | S segundos acumulados | descarta o resto do subset |

`--subset-budget` pega o caso que o timeout não vê: o subset inteiro é lento,
mas cada run termina abaixo do limite. Exemplo:

```bash
--task-timeout 1800 --task-retries 3 --subset-failures 2 --subset-budget 7200
```
