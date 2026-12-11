# shallow-eaqga

Repositório para formular um Algoritmo Genético Quântico com baixa profundidade e
atenção aos emaranhamentos.

O alvo é o **EAQGA** ([arXiv:2504.17923](https://arxiv.org/abs/2504.17923)) como
baseline, com um indivíduo binário próprio: `H^S` fixo, portas 1Q Hilbert,
floresta de CNOTs e mutação apenas nas 1Q.

## Instalação

```bash
make venv   # uv venv --clear .venv + uv pip install -r requirements.txt
make quick  # smoke test com .venv/bin/python
```

`make venv` sempre recria o ambiente (`--clear`), então não há prompt de
"ambiente já existe". Use `make quick` (ou `.venv/bin/python eaqga.py`); o
`python` do sistema não tem as dependências.

`--quick` é um perfil fixo (`S=10`, 2 subsets, 2 runs, `T=3`, pop 5, `H^S`
só na geração 0) e não aceita flags de experimento; para variar parâmetros,
rode sem `--quick`.

## Escopo

- **EAQGA fiel** (RY) é o baseline a bater.
- **Nosso indivíduo:** binário, `S = n`, `H^S` fixo + portas 1Q Hilbert +
  floresta de CNOTs.
- **Problema inicial:** portfólio QUBO (mesmos subconjuntos e período do paper,
  quando possível).
- **AQGA não será implementado**: os números de AQGA/GA do paper entram como
  referência publicada.
- Benchmarks contínuos ficam para depois.

## Estrutura

```text
eaqga/
├── eaqga/                  # pacote principal
│   ├── config.py           # configs, enums e guards
│   ├── instance.py         # QUBO, fitness e brute force
│   ├── portfolio.py        # dados, μ/Σ e QUBO do portfólio
│   ├── crossover.py        # pares correlacionados e florestas de CNOTs
│   ├── individuo.py        # genoma 1Q e circuito do híbrido
│   ├── population.py       # seleção, crossover/mutação e métricas
│   ├── runner.py           # laço do híbrido
│   ├── baseline.py         # EAQGA fiel (Algorithm 1)
│   ├── original_adapter.py # segundo baseline: motor QGA vendorizado
│   ├── original_crossover.py # crossover EA no indivíduo original
│   ├── history.py          # CSVs de execução/histórico
│   ├── fitness.py          # avaliação por shots
│   ├── b3.py               # draft B3/Ibovespa (experimental)
│   └── utils/              # terminal, formatação e barras
├── original/               # vendor do motor QGA antigo (com ajustes locais)
├── scripts/                # auxiliares: monitor, análise e tabelas
├── visualization/          # gráficos e animações
├── thesis/                 # E4: microbenchmarks e transpilação
├── docs/                   # especificação, decisões, planos e glossário
├── tests/                  # integridade e smoke test
├── data/                   # cache de preços (gerado; não versionado)
├── outputs/                # resultados (gerado; não versionado)
└── eaqga.py                # CLI dos experimentos
```

O antigo `reference/` foi removido. O código antigo que ainda importa está no
vendor `original/`; o `reference/README.md` descrevia uma consulta que já não
existe.

## Status

Implementação:

- [x] Documentação de arquitetura e baseline
- [x] Arquitetura: `S = n`, Leitura A, 1Q Hilbert + floresta de CNOTs
- [x] Baseline EAQGA fiel (`eaqga/baseline.py`) e híbrido (`eaqga/runner.py`)
- [x] Original vendorizado e reprodutível por seed (`eaqga/original_adapter.py`)
- [x] Pipeline de dados: `qiskit-finance 0.4.1` + `yfinance` com `auto_adjust=False`
- [x] Histórico por geração (`history-*.csv`), tabelas e curvas
- [x] Watchdog nativo (`--task-timeout`, `--task-retries`, `--subset-*`)
- [x] Crossover EA no indivíduo original (E2)
- [x] E4: microbenchmarks e transpilação em `thesis/`
- [x] Ablações de bias, seleção e mutação disponíveis como flags experimentais

Pesquisa em aberto:

- [ ] Validar o baseline contra as Tabelas I/II do paper
- [ ] Fechar a decisão de bias do híbrido
- [ ] Spec de genótipo/fenótipo
- [ ] Métrica primária de exploração e estatística final

## Flags experimentais

O default de cada flag é o protocolo principal. As variantes abaixo existem para
ablação/análise e não devem ser lidas como recomendação:

- `--selection-metric {best,mean,median}`: `best` é o default; `mean`/`median`
  são ablações (H1).
- `--bias-layer {none,pre,post,both}`: `none` é o default; a camada `H T^k H`
  é ablação (ver `docs/Improvements.md` §10).
- `--adaptive-mutation`: mutação adaptativa do FbQGA; ablação, não protocolo.
- `--universe b3`: draft B3/Ibovespa; o protocolo principal usa `sp500`.
- `--original-crossover-selection ea` e `--original-forest-shape {star,path}`:
  ablações do E2.
- `--crossover`, `--mutation-rate`, `--mutation-min-changes`: knobs de ablação
  do híbrido.

## Nomenclatura dos experimentos

- **E1–E4** (em `docs/history/PLANO.md` e `thesis/`): original, crossover EA,
  bias e transpilação.
- **H1–H6** (em `docs/Improvements.md`): experimentos do híbrido.

Os dois vocabulários são intencionais. Não use `E*` para experimentos do híbrido
nem `H*` para os do original/transpilação.

## Documentação

- `docs/01` — especificação do baseline EAQGA (referência viva).
- `docs/04` — memória e paralelismo do Aer (referência viva).
- `docs/leftovers.md` — decisões, alternativas e pontos em aberto.
- `docs/Improvements.md` — diagnóstico do híbrido e experimentos H1–H6.
- `docs/ABLATIONS.md` — catálogo das ablações rodadas e como reproduzir.
- `docs/history/PLANO.md` — plano E1–E4 executado; registro histórico.
- `docs/history/00`, `02`, `03` — documentos históricos, anteriores ao vendor.
