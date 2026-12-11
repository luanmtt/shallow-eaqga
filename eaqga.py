"""Experimento principal: EAQGA fiel × nosso híbrido, com dados reais.

O protocolo é o do paper: 10 subconjuntos disjuntos de 30 (e 40) ativos do
S&P 500, período 01/10/2023–30/09/2024, `T_max = 20`. Cada unidade de trabalho é
**uma execução** (subset, seed, algoritmo); o paralelismo é por execução, com
`joblib`, não por circuito.

Os dois algoritmos sempre rodam juntos: a comparação baseline × ours é o
produto do script, não um extra. A tabela agregada sai no terminal e, com
`--save-table`, também em CSV.

Cada execução grava duas saídas: ``runs-*.csv`` (uma linha por execução) e
``history-*.csv`` (uma linha por geração, com as colunas disponíveis em cada
algoritmo).

Por que por execução e não por circuito:

- cada `run()` do Aer tem um custo fixo alto (~100-170 ms em 16 qubits, medido
  na codebase antiga); paralelizar circuito a circuito só multiplica workers
  disputando CPU;
- um worker que roda a execução inteira reaproveita o interpretador e o cache de
  imports, e devolve uma linha de CSV pequena;
- o CSV é escrito **conforme as execuções terminam** (`generator_unordered`),
  então `Ctrl-C` não perde o que já rodou.

Memória: `statevector` é `16 B × 2^S`. Em `S=30` isso é 16 GiB; em `S=40`,
16 TiB. O paper usou MPS e nós também usamos MPS por default. Como cada worker
tem o próprio processo, a memória total é `n_jobs × custo(MPS)` — outra razão
para não exagerar em `--jobs`.

GPU (`statevector_gpu`) fica para depois: os benchmarks antigos deram 1.79× em
16 qubits e 0.98× em 24. Ver `docs/04-aer-memoria-e-gpu.md`.

Dois presets:

- ``default``: comparativo usual (híbrido com ``k=50``, original com 1024
  shots, S&P 500 atual, 30/40 ativos);
- ``paper``: protocolo do artigo — S&P 500 **de 2024-09-30** (constituintes da
  época, via revisão da Wikipedia), ``N ∈ {10, 20}``, ``T = 20``, 10 subsets,
  100 runs, ``p_a = 0.95``, ``p_s = 0.6``. Shots: **1 no baseline** (como no
  paper) e **50 nos nossos** (``ours`` e ``original``), para não handicapar os
  algoritmos desenhados com amostragem.

Uso:
    python eaqga.py --quick
    python eaqga.py --preset paper --quick
    python eaqga.py --preset paper
    python eaqga.py --sizes 30 --population 20 --runs 100 --save-table
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pickle
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from collections.abc import Iterator
from typing import TypedDict, cast

_ROOT = Path(__file__).resolve().parent

# O script se chama ``eaqga.py`` e convive com o pacote ``eaqga/``. Pacote tem
# precedência sobre módulo no mesmo diretório, mas não dependemos disso: a raiz
# vai para a frente do sys.path mesmo quando já está lá.
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))

import numpy as np
from joblib import Parallel, delayed

from eaqga.b3 import build_b3_portfolio
from eaqga.baseline import run_baseline
from eaqga.config import (
    BackendKind,
    BaselineConfig,
    BiasLayer,
    EvaluationMode,
    ForestShape,
    GateSet,
    HybridConfig,
    SelectionMetric,
)
from eaqga.history import HISTORY_COLUMNS, history_rows
from eaqga.instance import QUBOInstance
from eaqga.original_adapter import run_original
from eaqga.portfolio import (
    DEFAULT_UNIVERSE,
    PAPER_END,
    PAPER_START,
    RISK_AVERSION,
    build_portfolio,
    disjoint_universes,
    fetch_sp500_tickers,
)
from eaqga.runner import run_hybrid
from eaqga.utils.embellish import sepComment, stylePrint
from eaqga.utils.formats import formatValue

C = "#f5c2e7"
RUN_COLUMNS = (
    "size",
    "population",
    "generations",
    "shots",
    "initial_h",
    "fixed_h",
    "adaptive_mutation",
    "mutation_rate",
    "selection_metric",
    "bias_layer",
    "crossover_kind",
    "mutation_min_changes",
    "evaluation_mode",
    "p_a",
    "algorithm",
    "subset",
    "run",
    "seed",
    "best_bits",
    "best_fitness",
    "best_generation",
    "evaluations",
    "final_unique",
    "elapsed_s",
    "best_fitness_bits",
    "best_fitness_internal",
    "original_crossover_selection",
    "original_forest_shape",
    "original_selection",
    "original_tournament",
    "original_sigma_es",
    "original_annealing",
    "original_portas",
    "original_door_type",
)


class RunRow(TypedDict):
    """Linha do CSV de execuções (tipada para o pyright e para o leitor)."""

    size: int
    population: int
    generations: int
    shots: int
    initial_h: bool
    fixed_h: bool
    adaptive_mutation: bool
    mutation_rate: float
    selection_metric: str
    bias_layer: str
    crossover_kind: str
    mutation_min_changes: int
    evaluation_mode: str
    p_a: float
    algorithm: str
    subset: int
    run: int
    seed: int
    best_bits: str
    best_fitness: float
    best_generation: int
    evaluations: int
    final_unique: int
    elapsed_s: float
    best_fitness_bits: float
    best_fitness_internal: float
    original_crossover_selection: str
    original_forest_shape: str
    original_selection: str
    original_tournament: int
    original_sigma_es: bool
    original_annealing: bool
    original_portas: int
    original_door_type: int


class SummaryRow(TypedDict):
    """Linha da tabela agregada (terminal e CSV)."""

    size: int
    population: int
    algorithm: str
    subsets: int
    runs: int
    fitness_mean: float
    fitness_std: float
    reference: float
    gap_ref: float
    generation_mean: float
    elapsed_mean: float
    delta_pct_vs_baseline: float


ALGORITHMS = ("baseline", "ours", "original")

_QUICK_CONFLICTS = (
    "--preset",
    "--sizes",
    "--population",
    "--subsets",
    "--runs",
    "--generations",
    "--algorithms",
    "--original-runs",
    "--shots-baseline",
    "--shots-ours",
    "--shots-original",
    "--initial-h",
    "--no-initial-h",
    "--fixed-h",
    "--no-fixed-h",
    "--mutation-rate",
    "--adaptive-mutation",
    "--selection-metric",
    "--bias-layer",
    "--original-door-type",
    "--original-mutation",
    "--universe",
    "--as-of",
    "--seed",
)


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(
        token == flag or token.startswith(f"{flag}=")
        for token in argv
    )


@dataclass(frozen=True, slots=True)
class Protocol:
    """Parâmetros compartilhados pelos três algoritmos numa execução."""

    p_a: float
    p_s: float
    num_columns: int
    mutation_rate: float
    original_portas: int
    original_door_type: int
    original_elite: float
    original_crossover: float
    original_mutation: float
    original_crossover_selection: str = "vertical"
    original_forest_shape: ForestShape = ForestShape.STAR
    original_selection: str = "tournament"
    original_tournament: int = 3
    original_sigma_es: bool = False
    original_annealing: bool = False
    ours_crossover: str = "uniform"
    ours_min_changes: int = 1
    ours_evaluation: str = "scalar"


@dataclass(frozen=True, slots=True)
class Preset:
    """Configuração pré-pronta do experimento.

    ``paper`` reproduz o protocolo do artigo (período, universo da época, N, T,
    subsets, runs, ``p_a``, ``p_s``, ``q``) e mantém 1 shot no baseline; os
    nossos algoritmos usam 50. ``default`` é o comparativo usual (``k=50`` no
    híbrido, 1024 shots no original, universo atual).
    """

    name: str
    sizes: tuple[int, ...]
    populations: tuple[int, ...]
    subsets: int
    runs: int
    generations: int
    universe: str
    as_of: str | None
    original_runs: int
    shots: dict[str, int]
    protocol: Protocol


_PAPER_PROTOCOL = Protocol(
    p_a=0.95,          # paper: probabilidade de reproduzir o bit do melhor pai
    p_s=0.60,          # paper: probabilidade de selecionar um par
    num_columns=2,     # nosso indivíduo (não vem do paper)
    mutation_rate=0.10,  # nosso indivíduo (não vem do paper)
    original_portas=6,   # default do repositório original (qga.py)
    original_door_type=2,  # Hilbert
    original_elite=0.20,
    original_crossover=0.70,
    original_mutation=0.30,
    original_crossover_selection="vertical",
    original_selection="tournament",
    original_tournament=3,
    original_sigma_es=False,
    original_annealing=False,
)

PRESETS: dict[str, Preset] = {
    "default": Preset(
        name="default",
        sizes=(30, 40),
        populations=(20,),
        subsets=10,
        runs=100,
        generations=20,
        universe="sp500",
        as_of=None,
        original_runs=5,
        shots={"baseline": 1, "ours": 50, "original": 1024},
        protocol=_PAPER_PROTOCOL,
    ),
    "paper": Preset(
        name="paper",
        sizes=(30, 40),
        populations=(10, 20),
        subsets=10,
        runs=100,
        generations=20,
        universe="sp500",
        as_of="2024-09-30",
        original_runs=100,
        shots={"baseline": 1, "ours": 50, "original": 50},
        protocol=_PAPER_PROTOCOL,
    ),
}

SUMMARY_COLUMNS = (
    "size",
    "population",
    "algorithm",
    "subsets",
    "runs",
    "fitness_mean",
    "fitness_std",
    "reference",
    "gap_ref",
    "generation_mean",
    "elapsed_mean",
    "delta_pct_vs_baseline",
)


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Uma execução independente: (tamanho, subset, run, algoritmo)."""

    size: int
    population: int
    generations: int
    shots: int
    initial_h: bool
    fixed_h: bool
    algorithm: str
    subset: int
    run: int
    seed: int
    mu: np.ndarray
    sigma: np.ndarray
    protocol: Protocol
    progress: bool = False
    reference: float | None = None
    adaptive_mutation: bool = False
    selection_metric: str = SelectionMetric.BEST.value
    bias_layer: str = BiasLayer.NONE.value


def _run_one(spec: RunSpec) -> tuple[RunRow, list[dict[str, object]]]:
    """Roda uma execução e devolve a linha de CSV e o histórico por geração."""

    instance = QUBOInstance.from_returns(
        spec.mu,
        spec.sigma,
        q=RISK_AVERSION,
        name=f"sp500-{spec.size}-{spec.subset}",
    )

    start = time.perf_counter()

    if spec.algorithm == "original":
        result = run_original(
            instance,
            population_size=spec.population,
            generations=spec.generations,
            seed=spec.seed,
            shots=spec.shots,
            num_portas=spec.protocol.original_portas,
            door_type=spec.protocol.original_door_type,
            elite_size=spec.protocol.original_elite,
            crossover_rate=spec.protocol.original_crossover,
            mutation_rate=spec.protocol.original_mutation,
            selection_method=spec.protocol.original_selection,
            tournament_size=spec.protocol.original_tournament,
            crossover_selection=spec.protocol.original_crossover_selection,
            forest_shape=spec.protocol.original_forest_shape,
            p_s=spec.protocol.p_s,
            max_degree=(
                2
                if spec.protocol.original_forest_shape is ForestShape.PATH
                else None
            ),
            sigma_es=spec.protocol.original_sigma_es,
            annealing_window=spec.protocol.original_annealing,
        )
        elapsed = result.elapsed_s
    elif spec.algorithm == "baseline":
        config = BaselineConfig(
            population_size=spec.population,
            generations=spec.generations,
            shots=spec.shots,
            p_a=spec.protocol.p_a,
            p_s=spec.protocol.p_s,
            forest_shape=ForestShape.STAR,
            max_degree=None,
            paper_x_rule=False,
            seed=spec.seed,
            backend=BackendKind.MPS,
            verbose=False,
        )
        result = run_baseline(
            instance,
            config,
            progress=spec.progress,
            reference=spec.reference,
        )
        elapsed = time.perf_counter() - start
    else:
        config = HybridConfig(
            population_size=spec.population,
            generations=spec.generations,
            shots=spec.shots,
            num_columns=spec.protocol.num_columns,
            gate_set=GateSet.HILBERT_1Q,
            forest_shape=ForestShape.PATH,
            max_degree=2,
            mutation_rate=spec.protocol.mutation_rate,
            mutation_min_changes=spec.protocol.ours_min_changes,
            crossover_kind=spec.protocol.ours_crossover,
            adaptive_mutation=spec.adaptive_mutation,
            selection_metric=SelectionMetric(spec.selection_metric),
            bias_layer=BiasLayer(spec.bias_layer),
            p_s=spec.protocol.p_s,
            initial_h=spec.initial_h,
            fixed_h=spec.fixed_h,
            seed=spec.seed,
            backend=BackendKind.MPS,
            evaluation_mode=EvaluationMode(spec.protocol.ours_evaluation),
            verbose=False,
        )
        result = run_hybrid(
            instance,
            config,
            progress=spec.progress,
            reference=spec.reference,
        )
        elapsed = time.perf_counter() - start

    row: RunRow = {
        "size": spec.size,
        "population": spec.population,
        "generations": spec.generations,
        "shots": spec.shots,
        "initial_h": spec.initial_h,
        "fixed_h": spec.fixed_h,
        "adaptive_mutation": spec.adaptive_mutation,
        "mutation_rate": spec.protocol.mutation_rate,
        "selection_metric": spec.selection_metric,
        "bias_layer": spec.bias_layer,
        "crossover_kind": spec.protocol.ours_crossover,
        "mutation_min_changes": spec.protocol.ours_min_changes,
        "evaluation_mode": spec.protocol.ours_evaluation,
        "p_a": spec.protocol.p_a,
        "algorithm": spec.algorithm,
        "subset": spec.subset,
        "run": spec.run,
        "seed": spec.seed,
        "best_bits": result.best_bits,
        "best_fitness": float(
            result.best_fitness_bits
            if spec.algorithm == "original"
            else result.best_fitness
        ),
        "best_fitness_bits": float(
            result.best_fitness_bits
            if spec.algorithm == "original"
            else result.best_fitness
        ),
        "best_fitness_internal": float(result.best_fitness),
        "original_crossover_selection": spec.protocol.original_crossover_selection,
        "original_forest_shape": spec.protocol.original_forest_shape.value,
        "original_selection": spec.protocol.original_selection,
        "original_tournament": spec.protocol.original_tournament,
        "original_sigma_es": spec.protocol.original_sigma_es,
        "original_annealing": spec.protocol.original_annealing,
        "original_portas": spec.protocol.original_portas,
        "original_door_type": spec.protocol.original_door_type,
        "best_generation": int(result.best_generation),
        "evaluations": int(result.evaluations),
        "final_unique": len(
            {individual.bits for individual in result.final_population}
        ),
        "elapsed_s": elapsed,
    }

    history = history_rows(
        result,
        algorithm=spec.algorithm,
        size=spec.size,
        population=spec.population,
        generations=spec.generations,
        shots=spec.shots,
        initial_h=spec.initial_h,
        fixed_h=spec.fixed_h,
        selection_metric=(
            spec.selection_metric if spec.algorithm == "ours" else None
        ),
        subset=spec.subset,
        run=spec.run,
        seed=spec.seed,
    )

    return row, history


def _statevector_memory(size: int) -> str:
    """Memória de um statevector ``complex128`` (sem overhead do Aer)."""

    total = 16.0 * (2**size)

    for unit, scale in (("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if total >= scale:
            return f"{total / scale:.1f} {unit}"

    return f"{total:.0f} B"


def _local_search_reference(
    instance: QUBOInstance,
    *,
    restarts: int = 8,
    seed: int = 0,
) -> tuple[str, float]:
    """Referência barata: multi-start + 1-flip até não melhorar.

    **Não é ótimo global.** Para `S=30/40` o brute force do paper é inviável
    (`2^40 ≈ 10^12`); esta referência serve só para dar escala ao gap.
    """

    rng = np.random.default_rng(seed)
    matrix = instance.Q
    best_value = 0.0
    best_bits = "0" * instance.S

    for _ in range(restarts):
        x = rng.integers(0, 2, size=instance.S).astype(float)
        current = float(x @ matrix @ x)

        improved = True
        while improved:
            improved = False
            for index in range(instance.S):
                x[index] = 1.0 - x[index]
                candidate = float(x @ matrix @ x)
                if candidate > current + 1e-12:
                    current = candidate
                    improved = True
                else:
                    x[index] = 1.0 - x[index]

        if current > best_value:
            best_value = current
            best_bits = "".join("1" if bit else "0" for bit in x)

    return best_bits, best_value


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# Tarefas


def _parse_subset_exclusions(raw: str) -> dict[int | None, set[int]]:
    """Converte ``8,9`` ou ``40:8`` em índices de subset a excluir.

    A chave ``None`` guarda exclusões que valem para qualquer tamanho.
    """

    excluded: dict[int | None, set[int]] = {}

    for token in raw.replace(" ", "").split(","):
        if not token:
            continue

        scope, separator, index = token.partition(":")
        try:
            if separator:
                size = int(scope)
                subset = int(index)
                excluded.setdefault(size, set()).add(subset)
            else:
                excluded.setdefault(None, set()).add(int(scope))
        except ValueError:
            raise SystemExit(f"--exclude-subsets inválido: {token!r}.") from None

    if any(value < 0 for values in excluded.values() for value in values):
        raise SystemExit("--exclude-subsets não aceita índice negativo.")

    return excluded


def _build_tasks(
    mu: np.ndarray,
    sigma: np.ndarray,
    universes: dict[int, list[tuple[int, tuple[int, ...]]]],
    *,
    algorithms: list[str],
    populations: list[int],
    runs: int,
    original_runs: int,
    generations: int,
    shots: dict[str, int],
    initial_h: bool,
    fixed_h: bool,
    adaptive_mutation: bool,
    selection_metric: str,
    bias_layer: str,
    seed: int,
    protocol: Protocol,
    references: dict[int, float] | None = None,
    progress: bool = False,
) -> list[RunSpec]:
    tasks: list[RunSpec] = []

    for size, subsets in universes.items():
        for subset_index, indices in subsets:
            subset_mu = mu[list(indices)].copy()
            subset_sigma = sigma[np.ix_(indices, indices)].copy()

            for population in populations:
                for algorithm in algorithms:
                    limit = min(runs, original_runs) if algorithm == "original" else runs
                    for run in range(limit):
                        tasks.append(
                            RunSpec(
                                size=size,
                                population=population,
                                generations=generations,
                                shots=shots[algorithm],
                                initial_h=initial_h,
                                fixed_h=fixed_h,
                                adaptive_mutation=adaptive_mutation,
                                selection_metric=selection_metric,
                                bias_layer=bias_layer,
                                algorithm=algorithm,
                                subset=subset_index,
                                run=run,
                                seed=seed + 10_000 * subset_index + run,
                                mu=subset_mu,
                                sigma=subset_sigma,
                                protocol=protocol,
                                progress=progress,
                                reference=(references or {}).get(size),
                            )
                        )

    return tasks


def _run_all(
    tasks: list[RunSpec],
    path: Path,
    history_path: Path,
    *,
    jobs: int,
    backend: str = "loky",
    timings: dict[str, float] | None = None,
) -> list[RunRow]:
    path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[RunRow] = []
    started = time.perf_counter()
    interactive = sys.stdout.isatty() and not (
        tasks and tasks[0].progress
    )
    stride = max(1, len(tasks) // 20)

    with path.open("w", newline="", encoding="utf-8") as handle, (
        history_path.open("w", newline="", encoding="utf-8")
    ) as history_handle:
        fieldnames: list[str] = list(RUN_COLUMNS)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        history_writer = csv.DictWriter(
            history_handle,
            fieldnames=list(HISTORY_COLUMNS),
        )
        history_writer.writeheader()

        stream = cast(
            Iterator[tuple[RunRow, list[dict[str, object]]]],
            Parallel(
                n_jobs=jobs,
                backend=backend,
                return_as="generator_unordered",
                verbose=0,
            )(delayed(_run_one)(task) for task in tasks),
        )

        for index, (row, generations) in enumerate(stream, start=1):
            if index == 1 and timings is not None:
                timings["primeiro"] = time.perf_counter() - started
            writer.writerow(row)
            history_writer.writerows(generations)
            handle.flush()
            history_handle.flush()
            rows.append(row)

            if index % stride and index != len(tasks):
                continue

            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed else 0.0
            eta = ((len(tasks) - index) / rate if rate else 0.0) / 60
            line = (
                f"  {index}/{len(tasks)} execuções · {rate:.2f}/s · "
                f"ETA {eta:.1f} min"
            )
            print(f"\r{line}" if interactive else line, end="" if interactive else "\n", flush=True)

    print()
    if timings is not None:
        timings["execucao"] = time.perf_counter() - started
    return rows


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# Watchdog por tarefa


_WATCHDOG_TASK_ENV = "EAQGA_WATCHDOG_TASK"
_WATCHDOG_RESULT_ENV = "EAQGA_WATCHDOG_RESULT"


def _watchdog_worker() -> int:
    """Modo interno: executa uma única ``RunSpec`` vinda de um pickle."""

    task_path = os.environ.get(_WATCHDOG_TASK_ENV)
    result_path = os.environ.get(_WATCHDOG_RESULT_ENV)
    if not task_path or not result_path:
        print("worker do watchdog sem task/result no ambiente", file=sys.stderr)
        return 2

    try:
        with Path(task_path).open("rb") as handle:
            task = pickle.load(handle)
        row, history = _run_one(task)
        with Path(result_path).open("wb") as handle:
            pickle.dump((row, history), handle)
    except Exception as exc:  # noqa: BLE001 - o supervisor agrega
        print(f"worker falhou: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def _watchdog_run_task(
    task: RunSpec,
    timeout: int,
    directory: Path,
) -> tuple[RunRow, list[dict[str, object]]]:
    """Roda uma tarefa em subprocesso isolado, matando o grupo no timeout."""

    token = uuid.uuid4().hex
    task_path = directory / f"task-{token}.pkl"
    result_path = directory / f"result-{token}.pkl"
    with task_path.open("wb") as handle:
        pickle.dump(task, handle)

    env = os.environ.copy()
    env[_WATCHDOG_TASK_ENV] = str(task_path)
    env[_WATCHDOG_RESULT_ENV] = str(result_path)
    process = subprocess.Popen(
        [sys.executable, str(_ROOT / "eaqga.py")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    try:
        _, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        process.communicate()
        raise TimeoutError(
            f"timeout de {timeout}s (S={task.size}, N={task.population}, "
            f"{task.algorithm}, subset={task.subset}, run={task.run})"
        ) from None

    if process.returncode != 0:
        raise RuntimeError(
            f"worker retornou {process.returncode}: {stderr[-2000:]}"
        )
    if not result_path.exists():
        raise RuntimeError("worker não gerou resultado.")
    with result_path.open("rb") as handle:
        row, history = pickle.load(handle)
    return cast(RunRow, row), cast(list[dict[str, object]], history)


_RETRY_SEED_STRIDE = 1_000_003


def _task_group(task: RunSpec) -> tuple[int, int, str, int]:
    return (task.size, task.population, task.algorithm, task.subset)


def _drop_pending(
    pending: deque[tuple[RunSpec, int]],
    group: tuple[int, int, str, int],
) -> tuple[deque[tuple[RunSpec, int]], list[RunSpec]]:
    keep: deque[tuple[RunSpec, int]] = deque()
    dropped: list[RunSpec] = []
    for task, attempt in pending:
        if _task_group(task) == group:
            dropped.append(task)
        else:
            keep.append((task, attempt))
    return keep, dropped


def _run_all_watchdog(
    tasks: list[RunSpec],
    path: Path,
    history_path: Path,
    *,
    jobs: int,
    timeout: int,
    retries: int,
    subset_failures: int = 0,
    subset_budget: int = 0,
    timings: dict[str, float] | None = None,
) -> list[RunRow]:
    """Como ``_run_all``, mas com timeout e retry por tarefa.

    Cada tarefa roda em um subprocesso próprio. Se estourar ``timeout``, o
    grupo do processo é morto. Falhas são retentadas até ``retries`` tentativas;
    cada tentativa usa uma seed nova, para não repetir o mesmo circuito. Depois
    disso, a tarefa é abandonada e listada em ``watchdog-failures-*.txt``.

    Dois circuit breakers por subset (mesmo S, população e algoritmo):

    - ``subset_failures``: descarta o resto do subset após N abandonos;
    - ``subset_budget``: descarta o resto do subset após N segundos acumulados,
      mesmo que as tarefas estejam terminando (detecta MPS caro, não só trave).
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[RunRow] = []
    failures: list[RunSpec] = []
    skipped: list[RunSpec] = []
    abandoned: dict[tuple[int, int, str, int], int] = {}
    spent: dict[tuple[int, int, str, int], float] = {}
    retries_log: list[str] = []
    started = time.perf_counter()
    total = len(tasks)
    completed = 0
    stride = max(1, total // 20) if total else 1

    pending: deque[tuple[RunSpec, int]] = deque((task, 1) for task in tasks)

    def drop_group(group: tuple[int, int, str, int], reason: str) -> int:
        nonlocal pending, total
        keep, dropped = _drop_pending(pending, group)
        if not dropped:
            return 0
        pending = keep
        total -= len(dropped)
        skipped.extend(dropped)
        size, population, algorithm, subset = group
        print(
            f"  watchdog: subset ABANDONADO "
            f"(S={size}, N={population}, {algorithm}, subset={subset}) "
            f"após {reason} — {len(dropped)} tarefas descartadas",
            flush=True,
        )
        return len(dropped)

    with path.open("w", newline="", encoding="utf-8") as handle, (
        history_path.open("w", newline="", encoding="utf-8")
    ) as history_handle, tempfile.TemporaryDirectory(
        prefix="eaqga-watchdog-"
    ) as temp_dir:
        fieldnames: list[str] = list(RUN_COLUMNS)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        history_writer = csv.DictWriter(
            history_handle,
            fieldnames=list(HISTORY_COLUMNS),
        )
        history_writer.writeheader()

        with ThreadPoolExecutor(max_workers=jobs) as executor:
            active: dict[object, tuple[RunSpec, int, float]] = {}

            while pending or active:
                while pending and len(active) < jobs:
                    task, attempt = pending.popleft()
                    submitted = (
                        task
                        if attempt == 1
                        else replace(
                            task,
                            seed=task.seed + (attempt - 1) * _RETRY_SEED_STRIDE,
                        )
                    )
                    future = executor.submit(
                        _watchdog_run_task,
                        submitted,
                        timeout,
                        Path(temp_dir),
                    )
                    active[future] = (task, attempt, time.perf_counter())

                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    task, attempt, attempt_started = active.pop(future)
                    group = _task_group(task)
                    spent[group] = spent.get(group, 0.0) + (
                        time.perf_counter() - attempt_started
                    )

                    try:
                        row, generations = future.result()
                    except Exception as exc:  # noqa: BLE001
                        if attempt < retries:
                            retries_log.append(
                                f"S={task.size} N={task.population} "
                                f"{task.algorithm} subset={task.subset} "
                                f"run={task.run} tentativa={attempt + 1} "
                                f"seed={task.seed + attempt * _RETRY_SEED_STRIDE} "
                                f"(original {task.seed})"
                            )
                            print(
                                f"  watchdog: tentativa {attempt}/{retries} "
                                f"falhou ({task.algorithm}, S={task.size}, "
                                f"N={task.population}, subset={task.subset}, "
                                f"run={task.run}): {exc} — retentando com "
                                f"seed={task.seed + attempt * _RETRY_SEED_STRIDE}",
                                flush=True,
                            )
                            pending.append((task, attempt + 1))
                        else:
                            failures.append(task)
                            abandoned[group] = abandoned.get(group, 0) + 1
                            print(
                                f"  watchdog: ABANDONADO após {attempt} "
                                f"tentativas ({task.algorithm}, S={task.size}, "
                                f"N={task.population}, subset={task.subset}, "
                                f"run={task.run}): {exc}",
                                flush=True,
                            )

                            if (
                                subset_failures
                                and abandoned[group] >= subset_failures
                            ):
                                drop_group(group, f"{abandoned[group]} falhas")
                    else:
                        if completed == 0 and timings is not None:
                            timings["primeiro"] = time.perf_counter() - started
                        writer.writerow(row)
                        history_writer.writerows(generations)
                        handle.flush()
                        history_handle.flush()
                        rows.append(row)
                        completed += 1

                        if not completed % stride or completed == total:
                            elapsed = time.perf_counter() - started
                            rate = completed / elapsed if elapsed else 0.0
                            eta = (
                                (total - completed) / rate if rate else 0.0
                            ) / 60
                            print(
                                f"  {completed}/{total} execuções · "
                                f"{rate:.2f}/s · ETA {eta:.1f} min",
                                flush=True,
                            )

                    if subset_budget and spent[group] >= subset_budget:
                        drop_group(
                            group,
                            f"{spent[group]:.0f}s acumulados",
                        )

    if failures:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        failure_path = path.parent / f"watchdog-failures-{stamp}.txt"
        failure_path.write_text(
            "\n".join(
                f"S={task.size} N={task.population} {task.algorithm} "
                f"subset={task.subset} run={task.run}"
                for task in failures
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"  watchdog: {len(failures)} tarefas abandonadas → {failure_path}")

    if retries_log:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        retry_path = path.parent / f"watchdog-retries-{stamp}.txt"
        retry_path.write_text(
            "\n".join(retries_log) + "\n",
            encoding="utf-8",
        )
        print(f"  watchdog: {len(retries_log)} retentativas → {retry_path}")

    if skipped:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        skip_path = path.parent / f"watchdog-subset-skips-{stamp}.txt"
        skip_path.write_text(
            "\n".join(
                f"S={task.size} N={task.population} {task.algorithm} "
                f"subset={task.subset} run={task.run}"
                for task in skipped
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"  watchdog: {len(skipped)} tarefas ignoradas → {skip_path}")

    print()
    if timings is not None:
        timings["execucao"] = time.perf_counter() - started
    return rows


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# Agregação


def _subset_stats(
    rows: list[RunRow],
    size: int,
    population: int,
    algorithm: str,
) -> dict[int, tuple[float, float]]:
    values: dict[int, list[float]] = {}

    for row in rows:
        if (
            int(row["size"]) == size
            and row["population"] == population
            and row["algorithm"] == algorithm
        ):
            values.setdefault(row["subset"], []).append(
                row["best_fitness_bits"]
            )

    return {
        subset: (
            statistics.fmean(items),
            statistics.stdev(items) if len(items) > 1 else 0.0,
        )
        for subset, items in values.items()
    }


def _summary_rows(
    rows: list[RunRow],
    sizes: list[int],
    populations: list[int],
    references: dict[int, float],
) -> list[SummaryRow]:
    """Agrega as execuções no formato das Tabelas I/II.

    A média é a média das médias por subset (o paper reporta assim); o desvio é
    a média dos desvios por subset. ``delta_pct_vs_baseline`` só existe nas
    linhas que não são o baseline.
    """

    summary: list[SummaryRow] = []

    for size in sizes:
        for population in populations:
            means: dict[str, float] = {}
            block: list[SummaryRow] = []

            for algorithm in ALGORITHMS:
                stats = _subset_stats(rows, size, population, algorithm)
                if not stats:
                    continue

                average = statistics.fmean(mean for mean, _ in stats.values())
                spread = statistics.fmean(std for _, std in stats.values())
                means[algorithm] = average

                selected = [
                    row
                    for row in rows
                    if row["size"] == size
                    and row["population"] == population
                    and row["algorithm"] == algorithm
                ]

                block.append(
                    SummaryRow(
                        size=size,
                        population=population,
                        algorithm=algorithm,
                        subsets=len(stats),
                        runs=len(selected),
                        fitness_mean=average,
                        fitness_std=spread,
                        reference=references.get(size, float("nan")),
                        gap_ref=references.get(size, float("nan")) - average,
                        generation_mean=statistics.fmean(
                            row["best_generation"] for row in selected
                        ),
                        elapsed_mean=statistics.fmean(
                            row["elapsed_s"] for row in selected
                        ),
                        delta_pct_vs_baseline=float("nan"),
                    )
                )

            if "baseline" in means and means["baseline"]:
                for row in block:
                    if row["algorithm"] == "baseline":
                        continue
                    row["delta_pct_vs_baseline"] = (
                        (means[row["algorithm"]] - means["baseline"])
                        / means["baseline"]
                        * 100.0
                    )

            summary.extend(block)

    return summary


def _print_table(summary: list[SummaryRow], shots: dict[str, int]) -> None:
    """Imprime as duas linhas sempre; algoritmos ausentes viram ``—``.

    A comparação é o produto do script, então a tabela não muda de forma
    quando só um algoritmo roda: ela mostra o que faltou e marca o Δ% como
    indisponível.
    """

    header = (
        f"{'algoritmo':<10} {'fitness':>10} {'std':>10} "
        f"{'gap_ref':>10} {'gen méd':>8} {'tempo/run':>10} {'n':>4}"
    )
    blank = f"  {'—':>10} {'—':>10} {'—':>10} {'—':>8} {'—':>9} {'—':>4}"

    lookup = {
        (row["size"], row["population"], row["algorithm"]): row
        for row in summary
    }
    groups = sorted({(row["size"], row["population"]) for row in summary})

    for size, population in groups:
        runs = sum(
            lookup[(size, population, algorithm)]["runs"]
            for algorithm in ALGORITHMS
            if (size, population, algorithm) in lookup
        )

        print()
        print(
            sepComment(
                40,
                stylePrint(
                    f"S={size} · pop={population} · {runs} execuções",
                    C,
                    bold=True,
                ),
            )
        )
        print(f"  {stylePrint(header, C, bold=True)}")

        baseline_row = lookup.get((size, population, "baseline"))

        for algorithm in ALGORITHMS:
            row = lookup.get((size, population, algorithm))
            if row is None:
                print(f"  {algorithm:<10}{blank}")
                continue

            print(
                f"  {algorithm:<10} "
                f"{formatValue(row['fitness_mean'] * 100):>10} "
                f"{formatValue(row['fitness_std'] * 100):>10} "
                f"{formatValue(row['gap_ref'] * 100):>10} "
                f"{row['generation_mean']:>8.1f} "
                f"{row['elapsed_mean']:>9.1f}s "
                f"{row['runs']:>4}"
            )

            if algorithm == "baseline":
                continue

            if baseline_row is None or not baseline_row["fitness_mean"]:
                print(
                    f"  {stylePrint(f'Δ% {algorithm} vs baseline', C)}: — "
                    "(rode o baseline)"
                )
                continue

            delta = (
                (row["fitness_mean"] - baseline_row["fitness_mean"])
                / baseline_row["fitness_mean"]
                * 100.0
            )
            print(f"  {stylePrint(f'Δ% {algorithm} vs baseline', C)}: {delta:+.2f}%")

    print()
    print(
        f"  {stylePrint('nota', C)}: fitness e std multiplicados por 100, "
        "como nas Tabelas I/II."
    )
    print(
        f"  {stylePrint('nota', C)}: 'gap_ref' usa busca local multi-start; "
        "não é o ótimo global."
    )
    print(
        f"  {stylePrint('nota', C)}: shots por circuito: "
        + ", ".join(f"{name} {count}" for name, count in shots.items())
        + "."
    )


def _write_summary_csv(summary: list[SummaryRow], path: Path) -> Path:
    """Grava a tabela agregada (valores crus, sem o ×100 da tela)."""

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = list(SUMMARY_COLUMNS)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary:
            payload: dict[str, object] = {
                column: row[column] for column in SUMMARY_COLUMNS
            }
            if math.isnan(row["delta_pct_vs_baseline"]):
                payload["delta_pct_vs_baseline"] = ""
            writer.writerow(payload)

    return path


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# CLI


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara EAQGA fiel, híbrido e QGA original no portfólio.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        default="default",
        help="'paper' fixa o protocolo do artigo; 'default' é o comparativo usual.",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=None)
    parser.add_argument("--population", nargs="+", type=int, default=None)
    parser.add_argument("--subsets", type=int, default=None)
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=None,
        help=(
            "seed do sorteio dos subsets (default: --seed). Use outro valor "
            "para trocar as carteiras sem mudar as seeds das runs."
        ),
    )
    parser.add_argument(
        "--exclude-subsets",
        type=str,
        default="",
        help=(
            "subsets a excluir: '8,9' (todos os tamanhos) ou '40:8' "
            "(só S=40). O índice original é preservado no CSV."
        ),
    )
    parser.add_argument(
        "--subset-failures",
        type=int,
        default=0,
        help=(
            "watchdog: abandona o subset após N tarefas abandonadas e descarta "
            "as restantes; 0 desliga (default: 0)."
        ),
    )
    parser.add_argument(
        "--subset-budget",
        type=int,
        default=0,
        help=(
            "watchdog: descarta o resto do subset após N segundos acumulados, "
            "mesmo sem falha; 0 desliga (default: 0)."
        ),
    )
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=("baseline", "ours", "original"),
        default=["baseline", "ours", "original"],
        help="quais algoritmos rodam; a tabela sempre compara com o baseline.",
    )
    parser.add_argument(
        "--original-runs",
        type=int,
        default=None,
        help="execuções do original por subset (default do preset).",
    )
    parser.add_argument(
        "--shots-baseline",
        type=int,
        default=None,
        help="sobrepõe os shots do baseline (default do preset).",
    )
    parser.add_argument(
        "--shots-ours",
        type=int,
        default=None,
        help="sobrepõe os shots do híbrido (default do preset).",
    )
    parser.add_argument(
        "--shots-original",
        type=int,
        default=None,
        help="sobrepõe os shots do original (default do preset).",
    )
    parser.add_argument(
        "--initial-h",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="H^S na população inicial do híbrido (default: ligado).",
    )
    parser.add_argument(
        "--fixed-h",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="H^S nas gerações 1..T do híbrido (default: ligado).",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=None,
        help="p_mut do híbrido (default do preset).",
    )
    parser.add_argument(
        "--adaptive-mutation",
        action="store_true",
        help=(
            "ablação: p_mut adaptativa do FbQGA, sobe quando o std do fitness "
            "cai (teto 2 * --mutation-rate). Não faz parte do protocolo."
        ),
    )
    parser.add_argument(
        "--selection-metric",
        choices=tuple(metric.value for metric in SelectionMetric),
        default=SelectionMetric.BEST.value,
        help=(
            "critério de ranqueamento do híbrido: 'best' (default do protocolo) "
            "usa o melhor shot; 'mean'/'median' são ablações."
        ),
    )
    parser.add_argument(
        "--p-a",
        type=float,
        default=None,
        help=(
            "probabilidade de reproduzir o bit do pai no baseline (default do "
            "preset). Não se aplica ao ours, que não usa encoding RY."
        ),
    )
    parser.add_argument(
        "--crossover",
        choices=("uniform", "one_point", "none", "none_random"),
        default=None,
        help=(
            "crossover 1Q do ours: uniforme (default), 1 ponto por coluna, "
            "sem crossover (elite) ou sem crossover (pai sorteado)."
        ),
    )
    parser.add_argument(
        "--mutation-min-changes",
        type=int,
        default=None,
        help="mínimo de genes 1Q trocados por filho (default: 1).",
    )
    parser.add_argument(
        "--evaluation-mode",
        choices=("scalar", "vectorized"),
        default=None,
        help="avaliação do QUBO no ours: scalar (default) ou vectorized.",
    )
    parser.add_argument(
        "--bias-layer",
        choices=tuple(layer.value for layer in BiasLayer),
        default=BiasLayer.NONE.value,
        help=(
            "ablação: camada 1Q fixa (H T^k H) baseada no pai — 'pre', 'post', "
            "'both' ou 'none' (default do protocolo)."
        ),
    )
    parser.add_argument(
        "--original-mutation",
        type=float,
        default=None,
        help="p_mut do original (default do preset).",
    )
    parser.add_argument(
        "--original-crossover-selection",
        choices=("vertical", "horizontal", "mixed", "paper", "ea"),
        default=None,
        help=(
            "crossover do original (default do preset); 'ea' é a ablação do E2 "
            "que usa a floresta do EAQGA no genoma original."
        ),
    )
    parser.add_argument(
        "--original-forest-shape",
        choices=("star", "path"),
        default=None,
        help="topologia da floresta do crossover EA do E2 (default: star).",
    )
    parser.add_argument(
        "--original-door-type",
        type=int,
        choices=(-1, 0, 1, 2, 3, 4),
        default=None,
        help=(
            "conjunto de portas do original: -1 pure, 0 classical, "
            "1 clifford, 2 hilbert (default do preset), 3 1Q-only, "
            "4 hilbert sem portas de 3 qubits."
        ),
    )
    parser.add_argument(
        "--universe",
        choices=("sp500", "b3", "default"),
        default=None,
        help="'sp500' (protocolo), 'b3' (draft experimental) ou 'default' (30 large caps).",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="data dos constituintes do S&P 500 (default do preset).",
    )
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--task-timeout",
        type=int,
        default=0,
        help=(
            "watchdog: segundos por tarefa; 0 desliga. Ao estourar, o "
            "subprocesso é morto e a tarefa é retentada."
        ),
    )
    parser.add_argument(
        "--task-retries",
        type=int,
        default=3,
        help="watchdog: número máximo de tentativas por tarefa (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "outputs" / "eaqga",
    )
    parser.add_argument(
        "--backend",
        choices=("loky", "threading"),
        default="loky",
        help="'loky' isola processos; 'threading' evita o import por worker.",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="barra por geração (default: ligada só com --jobs 1).",
    )
    parser.add_argument(
        "--timings",
        action="store_true",
        help="imprime o tempo de cada fase (dados, referência, 1º resultado).",
    )
    parser.add_argument(
        "--save-table",
        action="store_true",
        help="grava a tabela agregada em summary-<timestamp>.csv.",
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "perfil fixo: S=10, 2 subsets, 2 runs, 3 gerações, pop 5; "
            "H^S só na geração 0; não combina com flags de experimento."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if os.environ.get(_WATCHDOG_TASK_ENV):
        return _watchdog_worker()

    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = _parse_args(argv)

    if args.quick:
        conflicts = [
            flag
            for flag in _QUICK_CONFLICTS
            if _has_flag(raw_args, flag)
        ]
        if conflicts:
            raise SystemExit(
                "--quick é um perfil fixo e não aceita "
                f"{', '.join(conflicts)}. Rode sem --quick e passe os "
                "parâmetros explicitamente."
            )

    preset = PRESETS[args.preset]

    # Preset preenche o que não foi passado na linha de comando.
    args.sizes = args.sizes or list(preset.sizes)
    args.population = args.population or list(preset.populations)
    args.subsets = args.subsets if args.subsets is not None else preset.subsets
    args.runs = args.runs if args.runs is not None else preset.runs
    args.generations = args.generations if args.generations is not None else preset.generations
    args.original_runs = (
        args.original_runs if args.original_runs is not None else preset.original_runs
    )
    args.universe = args.universe or preset.universe
    args.as_of = args.as_of if args.as_of is not None else preset.as_of

    shots = dict(preset.shots)
    for algorithm, value in (
        ("baseline", args.shots_baseline),
        ("ours", args.shots_ours),
        ("original", args.shots_original),
    ):
        if value is None:
            continue
        if value < 1:
            raise SystemExit(f"--shots-{algorithm} deve ser >= 1.")
        shots[algorithm] = value

    initial_h = True if args.initial_h is None else args.initial_h
    fixed_h = True if args.fixed_h is None else args.fixed_h

    protocol = preset.protocol
    for name, value in (
        ("--mutation-rate", args.mutation_rate),
        ("--original-mutation", args.original_mutation),
    ):
        if value is None:
            continue
        if not 0.0 <= value <= 1.0:
            raise SystemExit(f"{name} deve estar em [0, 1].")
    if args.mutation_rate is not None:
        protocol = replace(protocol, mutation_rate=args.mutation_rate)
    if args.original_mutation is not None:
        protocol = replace(
            protocol,
            original_mutation=args.original_mutation,
        )
    if args.original_door_type is not None:
        protocol = replace(
            protocol,
            original_door_type=args.original_door_type,
        )
    if args.mutation_min_changes is not None:
        if args.mutation_min_changes < 0:
            raise SystemExit("--mutation-min-changes deve ser >= 0.")
        protocol = replace(
            protocol, ours_min_changes=args.mutation_min_changes
        )
    if args.crossover is not None:
        protocol = replace(protocol, ours_crossover=args.crossover)
    if args.evaluation_mode is not None:
        protocol = replace(protocol, ours_evaluation=args.evaluation_mode)
    if args.p_a is not None:
        if not 0.0 < args.p_a < 1.0:
            raise SystemExit("--p-a deve estar em (0, 1).")
        protocol = replace(protocol, p_a=args.p_a)
    if args.original_crossover_selection is not None:
        protocol = replace(
            protocol,
            original_crossover_selection=args.original_crossover_selection,
        )
    if args.original_forest_shape is not None:
        protocol = replace(
            protocol,
            original_forest_shape=ForestShape(args.original_forest_shape),
        )

    if args.quick:
        # Perfil fixo: nada aqui depende de flags de experimento.
        args.sizes = [10]
        args.subsets = 2
        args.runs = 2
        args.generations = 3
        args.population = [5]
        args.original_runs = 1
        args.algorithms = list(ALGORITHMS)
        args.universe = "default"
        args.as_of = None
        args.seed = 0
        initial_h = True
        fixed_h = False

    if args.jobs < 1 and args.jobs != -1:
        raise SystemExit("--jobs deve ser >= 1 ou -1.")
    if args.task_timeout < 0:
        raise SystemExit("--task-timeout deve ser >= 0.")
    if args.task_retries < 1:
        raise SystemExit("--task-retries deve ser >= 1.")
    if args.subset_failures < 0:
        raise SystemExit("--subset-failures deve ser >= 0.")
    if args.subset_budget < 0:
        raise SystemExit("--subset-budget deve ser >= 0.")
    if args.original_runs < 1:
        raise SystemExit("--original-runs deve ser >= 1.")
    if args.as_of is not None and args.universe != "sp500":
        raise SystemExit("--as-of só faz sentido com --universe sp500.")

    timings: dict[str, float] = {}
    clock = time.perf_counter()

    print(sepComment(40, stylePrint("EAQGA", C, bold=True)))
    print(f"  {stylePrint('• preset', C)}: {preset.name}")
    print(
        f"  {stylePrint('• grade', C)}: S={', '.join(map(str, args.sizes))} · "
        f"pop={', '.join(map(str, args.population))} · "
        f"{args.subsets} subsets × {args.runs} runs · T={args.generations} · "
        f"original {args.original_runs} runs"
    )
    print(f"  {stylePrint('• período', C)}: {PAPER_START}..{PAPER_END}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if args.universe == "b3":
            data = build_b3_portfolio(
                refresh=args.refresh,
                strict=False,
            )
            universe_label = "B3 draft"
        else:
            symbols = (
                fetch_sp500_tickers(refresh=args.refresh, as_of=args.as_of)
                if args.universe == "sp500"
                else DEFAULT_UNIVERSE
            )
            data = build_portfolio(
                symbols,
                PAPER_START,
                PAPER_END,
                refresh=args.refresh,
                strict=False,
            )
            if args.universe == "default":
                universe_label = "30 large caps"
            elif args.as_of:
                universe_label = f"S&P 500 em {args.as_of}"
            else:
                universe_label = "S&P 500 atual"

    timings["dados"] = time.perf_counter() - clock
    print(f"  {stylePrint('• universo', C)}: {data.S} ativos · {universe_label}")
    print(f"  {stylePrint('• dados', C)}: {data.summary()}")

    position = {ticker: index for index, ticker in enumerate(data.tickers)}
    universes: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    subset_rows: list[tuple[int, int, str]] = []
    excluded_subsets = _parse_subset_exclusions(args.exclude_subsets)
    subset_seed = args.seed if args.subset_seed is None else args.subset_seed

    for size in args.sizes:
        needed = size * args.subsets
        if needed > data.S:
            print(
                stylePrint(
                    f"  S={size} exige {needed} tickers e só há {data.S}.",
                    "#ff6b6b",
                    bold=True,
                )
            )
            return 2

        drawn = disjoint_universes(
            data.tickers,
            size,
            args.subsets,
            random.Random(subset_seed),
        )

        selected: list[tuple[int, tuple[int, ...]]] = []
        for index, tickers in enumerate(drawn):
            if index in excluded_subsets.get(None, ()) or index in excluded_subsets.get(size, ()):
                continue
            selected.append((index, tuple(position[ticker] for ticker in tickers)))
            subset_rows.append((size, index, " ".join(tickers)))

        if not selected:
            print(
                stylePrint(
                    f"  S={size}: todos os subsets foram excluídos.",
                    "#ff6b6b",
                    bold=True,
                )
            )
            return 2

        universes[size] = selected

        if len(selected) != args.subsets:
            print(
                f"  {stylePrint('• subsets', C)}: S={size} com "
                f"{len(selected)}/{args.subsets} subsets"
            )

    if args.subset_seed is not None or args.exclude_subsets:
        print(
            f"  {stylePrint('• subsets', C)}: seed={subset_seed} · "
            f"excluídos={args.exclude_subsets or 'nenhum'}"
        )

    print(
        f"  {stylePrint('• memória', C)}: statevector em S="
        f"{max(args.sizes)} exigiria {_statevector_memory(max(args.sizes))}; "
        "usando MPS."
    )
    print(
        f"  {stylePrint('• protocolo', C)}: p_a={protocol.p_a} · "
        f"p_s={protocol.p_s} · p_mut={protocol.mutation_rate} · "
        f"adaptive_mut={args.adaptive_mutation} · "
        f"selection={args.selection_metric} · "
        f"bias={args.bias_layer} · "
        f"p_mut_original={protocol.original_mutation} · "
        f"original_door={protocol.original_door_type} · "
        f"T={args.generations} · shots={shots} · "
        f"initial_h={initial_h} · fixed_h={fixed_h}"
    )

    clock = time.perf_counter()
    references: dict[int, float] = {}

    for size, subsets in universes.items():
        values = []

        for _, indices in subsets:
            instance = QUBOInstance.from_returns(
                data.mu[list(indices)],
                data.sigma[np.ix_(indices, indices)],
                q=RISK_AVERSION,
                name=f"ref-{size}",
            )
            _, reference = _local_search_reference(instance, seed=args.seed)
            values.append(reference)

        references[size] = statistics.fmean(values)

    timings["referencia"] = time.perf_counter() - clock

    show_progress = args.progress if args.progress is not None else args.jobs == 1
    if show_progress and args.jobs != 1:
        print(
            f"  {stylePrint('• progresso', C)}: desligado (jobs={args.jobs}; "
            "use --jobs 1 para a barra por geração)."
        )
        show_progress = False

    tasks = _build_tasks(
        data.mu,
        data.sigma,
        universes,
        algorithms=args.algorithms,
        populations=args.population,
        runs=args.runs,
        original_runs=args.original_runs,
        generations=args.generations,
        shots=shots,
        initial_h=initial_h,
        fixed_h=fixed_h,
        adaptive_mutation=args.adaptive_mutation,
        selection_metric=args.selection_metric,
        bias_layer=args.bias_layer,
        seed=args.seed,
        protocol=protocol,
        references=references,
        progress=show_progress,
    )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    output = args.output / f"runs-{stamp}.csv"
    history_output = args.output / f"history-{stamp}.csv"
    subsets_output = args.output / f"subsets-{stamp}.csv"

    subsets_output.parent.mkdir(parents=True, exist_ok=True)
    with subsets_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("size", "subset", "tickers"))
        writer.writerows(subset_rows)

    print(f"  {stylePrint('• tarefas', C)}: {len(tasks)} · jobs={args.jobs} · backend={args.backend}")
    print(f"  {stylePrint('• saída', C)}: {output}")
    print(f"  {stylePrint('• histórico', C)}: {history_output}")
    print(f"  {stylePrint('• subsets', C)}: {subsets_output}")

    if args.jobs == 1:
        print(f"  {stylePrint('• workers', C)}: processo único (sem spawn)")
    else:
        print(
            f"  {stylePrint('• workers', C)}: {args.jobs} processos — o 1º "
            "resultado demora ~1-2 s (import do Qiskit em cada worker)"
        )
    print()

    if args.task_timeout > 0:
        watchdog_jobs = os.cpu_count() or 1 if args.jobs == -1 else args.jobs
        if args.backend != "loky":
            print(
                f"  {stylePrint('• watchdog', C)}: subprocessos por tarefa; "
                "--backend é ignorado."
            )
        print(
            f"  {stylePrint('• watchdog', C)}: timeout={args.task_timeout}s · "
            f"tentativas={args.task_retries} · jobs={watchdog_jobs} · "
            f"subset-failures={args.subset_failures} · "
            f"subset-budget={args.subset_budget}s"
        )
        rows = _run_all_watchdog(
            tasks,
            output,
            history_output,
            jobs=watchdog_jobs,
            timeout=args.task_timeout,
            retries=args.task_retries,
            subset_failures=args.subset_failures,
            subset_budget=args.subset_budget,
            timings=timings,
        )
    else:
        if args.subset_failures or args.subset_budget:
            print(
                f"  {stylePrint('• watchdog', C)}: --subset-failures e "
                "--subset-budget exigem --task-timeout; ignorados."
            )
        rows = _run_all(
            tasks,
            output,
            history_output,
            jobs=args.jobs,
            backend=args.backend,
            timings=timings,
        )

    summary = _summary_rows(rows, args.sizes, args.population, references)
    _print_table(summary, shots)

    if args.save_table:
        table_path = _write_summary_csv(
            summary,
            args.output / f"summary-{stamp}.csv",
        )
        print(f"\n  {stylePrint('tabela.csv', C)}: {table_path}")

    if args.timings:
        print()
        print(f"  {stylePrint('• tempos', C)}:")
        print(f"      dados         {timings.get('dados', 0.0):6.2f}s")
        print(f"      referência    {timings.get('referencia', 0.0):6.2f}s")
        print(f"      1º resultado  {timings.get('primeiro', 0.0):6.2f}s")
        print(f"      execução      {timings.get('execucao', 0.0):6.2f}s")
    print(f"\n  {stylePrint('runs.csv', C)}: {output}")
    print(f"  {stylePrint('history.csv', C)}: {history_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
