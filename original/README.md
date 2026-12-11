# original/ — motor do QGA antigo (vendorizado, com ajustes locais)

Cópia dos arquivos do repositório `~/projects/qga` (commit `d8dbc36`), feita em
2026-11-01, para servir de segundo baseline. **Não é byte-idêntica**: os dois
ajustes locais abaixo são necessários para o experimento e devem ser reaplicados
se o vendor for atualizado.

| arquivo | origem |
|---|---|
| `src/Individuo.py` | `quantum/src/Individuo.py` |
| `src/ParallelQuantumGA.py` | `quantum/src/ParallelQuantumGA.py` |
| `src/config.py` | `quantum/src/config.py` |
| `src/metrics.py` | `quantum/src/metrics.py` |
| `utils/*` | `utils/*` |

## Ajustes locais

1. **`src/Individuo.py`:** preâmbulo de `sys.path` para resolver `config` e
   `utils` sem instalar o repositório antigo.
2. **`src/Individuo.py` + `src/config.py`:** `door_type=4` (`hilbert_no_3q`),
   usado pela ablação `--original-door-type 4` — Hilbert 1Q + CNOT/SWAP, sem
   portas de 3 qubits.

Fora esses dois pontos, não edite estes arquivos. Se precisar mudar
comportamento, prefira o adapter (`eaqga/original_adapter.py`). Se re-vendorizar,
reaplique os ajustes e rode `tests/check_integrity.py`.

## O que ficou de fora

- `benchmark_functions.py`: ninguém no motor importa — só o `qga.py` antigo
  usava. Como o nosso problema é o QUBO (domínio `(0,1)`, 1 qubit por
  variável), a função de fitness vem de `QUBOInstance`, não de benchmark.
- `visualization/`, `notebooks/`, `scripts/`, `qga.py`: são a casca do CLI
  antigo, não o motor.

## Por que `utils/` veio junto

`ParallelQuantumGA.py` importa `utils.progressbar`, `utils.formats` e
`utils.embellish` no topo. Sem essas três cópias o motor não importa. Elas são
utilitários de terminal, não visualização: `visualization/` ficou de fora.

## Por que `src/`

`ParallelQuantumGA.py` faz `from src.Individuo import *`, e `Individuo.py` faz
`from config import GAConfig`. A estrutura de diretórios é parte do contrato de
import: com `original/` e `original/src` no `sys.path`, tudo resolve sem tocar
em uma linha.

## Como é usado

`eaqga/original_adapter.py`:

1. coloca `original/` e `original/src` no `sys.path`;
2. importa `src.Individuo` **e** `ParallelQuantumGA` (mesmo objeto de módulo);
3. define `N_QUBITS = 1` (1 qubit por variável = binário), sem editar o arquivo;
4. troca o símbolo `AerSimulator` do módulo por MPS quando o backend é MPS
   (em 30 qubits, `AerSimulator()` automático tentaria statevector de 16 GiB);
5. roda o motor com `verbose=False` e captura o stdout.
