"""Crossover EAQGA aplicado ao genoma do indivíduo original.

O original não persiste a floresta: o genoma é uma matriz ``(qubits, colunas)``
em que cada coluna é uma camada de portas com qubits disjuntos e uma porta
multi-qubit ocupa as células de todos os qubits participantes.

Este módulo troca apenas a construção dos filhos:

1. constrói a floresta de CNOTs do EAQGA a partir dos bitstrings dos pais;
2. reserva as últimas colunas do genoma para as camadas da floresta
   (a camada 1Q herdada vem antes, como no híbrido);
3. preenche os qubits livres dessas colunas com genes do pai, aceitando uma
   porta multi-qubit só quando todos os participantes estão livres;
4. mantém as colunas restantes idênticas às do pai.

O orçamento de ``num_portas`` colunas e a mutação/seleção do original não
mudam.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Final

import numpy as np

from .config import ForestShape
from .crossover import Forest, build_crossover_forest

__all__ = ["crossover_ea"]

_KGENE: Final[tuple[str, None, None, None]] = ("K", None, None, None)


def _gene_cell(value: object) -> tuple[object, ...] | None:
    """Normaliza uma célula do genoma em tupla ``(op, c1, c2, alvo)``."""

    if value is None:
        return None
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return None


def _empty_genome(qubits: int, columns: int) -> np.ndarray:
    genome = np.empty((qubits, columns), dtype=object)
    for qubit in range(qubits):
        for column in range(columns):
            genome[qubit, column] = _KGENE
    return genome


def _participants(
    cell: tuple[object, ...] | None,
    gate_1q: frozenset[str],
    gate_2q: frozenset[str],
    gate_3q: frozenset[str],
) -> tuple[int, ...] | None:
    """Qubits ocupados por uma porta, ou ``None`` para ``K``/desconhecida."""

    if cell is None:
        return None

    op = cell[0]
    if op in gate_1q:
        target = cell[3]
        return None if target is None else (int(target),)
    if op in gate_2q:
        control, target = cell[1], cell[3]
        if control is None or target is None:
            return None
        return (int(control), int(target))
    if op in gate_3q:
        first, second, target = cell[1], cell[2], cell[3]
        if first is None or second is None or target is None:
            return None
        return (int(first), int(second), int(target))
    return None


def _copy_column(
    genome: np.ndarray,
    column: int,
    source: np.ndarray,
    used: set[int],
    gate_1q: frozenset[str],
    gate_2q: frozenset[str],
    gate_3q: frozenset[str],
) -> None:
    """Copia a coluna de ``source`` só onde ela não conflita com ``used``."""

    for qubit in range(genome.shape[0]):
        if qubit in used:
            continue

        cell = _gene_cell(source[qubit, column])
        occupants = _participants(cell, gate_1q, gate_2q, gate_3q)
        if cell is None or cell[0] == "K" or occupants is None:
            continue
        if any(occupant in used for occupant in occupants):
            continue

        for occupant in occupants:
            genome[occupant, column] = cell
        used.update(occupants)


def _build_genome(
    parent,
    forest: Forest,
    columns: int,
    gate_1q: frozenset[str],
    gate_2q: frozenset[str],
    gate_3q: frozenset[str],
) -> np.ndarray:
    qubits = int(parent.num_qubits)
    genome = _empty_genome(qubits, columns)

    layers = tuple(forest.layers[:columns])
    inherited = columns - len(layers)

    used: set[int] = set()
    for column in range(inherited):
        _copy_column(
            genome,
            column,
            parent.genoma,
            used,
            gate_1q,
            gate_2q,
            gate_3q,
        )
        used.clear()

    for offset, layer in enumerate(layers):
        column = inherited + offset
        used.clear()
        for edge in layer:
            control, target = int(edge.control), int(edge.target)
            gene = ("CNOT", control, None, target)
            genome[control, column] = gene
            genome[target, column] = gene
            used.update((control, target))

        _copy_column(
            genome,
            column,
            parent.genoma,
            used,
            gate_1q,
            gate_2q,
            gate_3q,
        )

    return genome


def crossover_ea(
    parent1,
    parent2,
    *,
    spawn: Callable[[], object],
    first_bits: str,
    second_bits: str,
    coupling: object,
    t: int,
    t_max: int,
    p_s: float,
    num_portas: int | None = None,
    shape: ForestShape = ForestShape.STAR,
    max_degree: int | None = None,
    rng: random.Random | None = None,
) -> tuple[object, object]:
    """Crossover EAQGA para dois indivíduos do QGA original.

    ``spawn`` cria um filho vazio já na geração correta (é o construtor do
    original, injetado pelo adapter para este módulo não importar o motor).
    """

    if not isinstance(shape, ForestShape):
        raise TypeError(f"shape deve ser ForestShape, recebeu {type(shape).__name__}.")
    if shape is ForestShape.STAR:
        if max_degree is not None:
            raise ValueError("ForestShape.STAR não usa max_degree; passe None.")
    elif max_degree is None or max_degree < 2:
        raise ValueError("PATH/BOUNDED exigem max_degree >= 2.")

    if num_portas is not None and (
        isinstance(num_portas, bool)
        or not isinstance(num_portas, int)
        or num_portas < 1
    ):
        raise ValueError("num_portas deve ser int >= 1 ou None.")

    columns = min(
        int(parent1.num_portas),
        int(parent1.genoma.shape[1]),
        int(parent2.num_portas),
        int(parent2.genoma.shape[1]),
        num_portas if num_portas is not None else int(parent1.num_portas),
    )

    size = int(parent1.num_variaveis)
    if len(first_bits) != size or len(second_bits) != size:
        raise ValueError(
            "bitstrings dos pais devem ter o tamanho de num_variaveis."
        )
    if int(parent2.num_qubits) != int(parent1.num_qubits):
        raise ValueError("pais com número de qubits diferente.")

    gate_1q = frozenset(parent1.PORTAS1Q)
    gate_2q = frozenset(parent1.PORTAS2Q)
    gate_3q = frozenset(parent1.PORTAS3Q)

    if "CNOT" not in gate_2q:
        raise ValueError(
            f"door_type={parent1.door_type} não admite CNOT; "
            "crossover EA exige portas de 2 qubits."
        )

    selected_rng = rng if rng is not None else random.Random(0)

    children = [spawn(), spawn()]
    parents = (parent1, parent2)

    for child, parent in zip(children, parents):
        forest = build_crossover_forest(
            first_bits,
            second_bits,
            coupling,
            t=t,
            t_max=t_max,
            p_s=p_s,
            shape=shape,
            max_degree=max_degree,
            rng=selected_rng,
        )
        child.genoma = _build_genome(
            parent,
            forest,
            columns,
            gate_1q,
            gate_2q,
            gate_3q,
        )
        child.num_portas = columns

    return children[0], children[1]

