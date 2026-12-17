# AGENTS.md

Pure-Python harmony search (HS) optimizer, used largely as a learning tool, so clear comments and docs matter as much as the code. Standard library only, Python >=3.11: no runtime dependencies (pytest, pytest-cov and ruff are the `dev` extra).

## Commands
- Setup: `pip install -e ".[dev]"`. Use `.venv/bin/` if a local venv exists.
- Check: `ruff check` and `pytest` from the repo root; CI runs both. pytest enforces 100% **branch** coverage, so every new branch needs a test.
- Single test: `pytest --no-cov tests/test_api.py::test_worker_runs_search`. Without `--no-cov`, the coverage threshold fails any partial run.
- Real output: `cd examples && PYTHONPATH=.. python 2-D_continuous_seed.py`. It's a single seeded run and must print best fitness 3.9992441742581275, the same as 1.5.0. Most other examples use every CPU and take seconds. The pressure vessel should be feasible near 6060-6100, and the knapsack should find 1458 at weight 749.

## Layout
- `pyharmonysearch/search.py`: `harmony_search()` validates every argument up front, then does `num_runs` independent runs. With one process it runs them in-process; otherwise it uses a `ProcessPoolExecutor` (`_run_in_processes()`). It also defines:
  - `_run()`: one search.
  - `_Memory`: the harmony memory.
  - `_key()`: the ordering.
  - `_worker()`: the function each worker process runs.
  - The results: `Harmony`, `Run` and `Result`.
- `pyharmonysearch/variables.py`: `Continuous`, `Discrete` and `Fixed`. Each implements the private methods `_sample(rng)`, `_adjust(value, rng, settings)` (not `Fixed`) and `_check(value)`, which validates an `initial_harmonies` value and returns the value to store.
- `pyharmonysearch/__init__.py`: exports, plus a module `__getattr__` that raises `ImportError` with a migration hint for names removed in 2.0.
- `examples/*.py`: the main teaching material.
  - Each starts with a comment stating the problem and its optimum in plain language, then what it demonstrates.
  - Each setting that isn't a default gets a short comment saying why.
  - A new example needs a row in the README's EXAMPLES table, plus a REFERENCES entry if it comes from the literature.

## Invariants
- **Seeded runs reproduce 1.5.0 exactly** (one run, no `Fixed`); `test_seeded_run_reproduces_1_5_0` pins this.
  - Keep the order of random draws: hmcr, then `randrange(hms)` (which draws the same as 1.x's `randint(0, hms - 1)`), then par, then the variable's own draws. `Fixed` draws nothing.
  - Keep the continuous update's `(distance) * r * mpap` multiplication order, so the floats match.
  - Run 0 is seeded with `seed`; later runs get `Random(seed).getrandbits(64)` seeds. Never use the global `random` module.
- **Ordering is one key**, `_key() = (violation, ±fitness)`, where smaller is better. That's Deb's feasibility rules, with fitness breaking ties between equal violations.
  - Worst is the max key and best is the min key; on ties, the first one counts.
  - A new harmony replaces the worst only if its key is strictly smaller and its values aren't already in memory.
  - `_Memory.add()` checks the cached key before the O(hms) duplicate scan, for speed.
  - The initial memory isn't deduplicated: when `hms` exceeds the number of possible harmonies, deduplicating would never finish.
- **Harmonies are immutable**, so history snapshots share them instead of deep-copying.
- **Fitness, then violation**, are called in that order on the same tuple. This is documented, so users can cache shared work. NaN fitness and a negative or NaN violation raise `ValueError`.
- **`Discrete` lookups:** a `range` is kept as is and looked up with `range.index(operator.index(v))`, because a float lookup in a range is a linear scan. Other values go in a dict, and `len(dict) == len(values)` rejects equal-but-different values such as `0`/`False` and `0.0`/`-0.0`.
- **New `Run` or `Result` fields** need updates in `_run()` or `harmony_search()` and in the README's Results section. `Result.elapsed_time` is `compare=False`, so seeded results compare equal.

## Multiprocessing
These rules come from hangs found in testing; don't relax them.
- **Use `concurrent.futures.ProcessPoolExecutor`, not `multiprocessing.Pool`.** `Pool` waits forever when a worker dies (SIGKILL, the OOM killer, `os._exit()`). The executor raises `BrokenProcessPool`, which the parent rewraps with an explanation.
- **Never kill or terminate workers.** That covers `executor._processes` and 3.14's `terminate_workers()` and `kill_workers()`. A worker killed while it holds a queue lock, or partway through writing a result, hangs the rest of the pool.
  - To stop early, the parent sets a shared stop flag, then calls `shutdown(wait=False, cancel_futures=True)`.
    - The flag is a `multiprocessing.RawValue('b', 0)`, made fresh for each search and passed to the workers through `_init_worker`.
    - `_worker()` wraps fitness, so a running run raises `_Stopped` at its next fitness call and `_run()`'s draws are untouched.
  - The `with` block then waits for the runs still going.
- **Ctrl+C:** workers handle SIGINT with `_interrupt_run()`, unless SIGINT was already ignored.
  - It raises `KeyboardInterrupt` only while `_in_run` is true, so a slow fitness call stops at once.
  - Otherwise it ignores the signal, so a worker isn't interrupted while it's using the queues. The parent gets its own `KeyboardInterrupt` and stops the search.
- **Everything a worker returns must unpickle in the parent.** Otherwise the executor reports a broken pool and hides the real error.
  - `_worker()` pickles the `Run` itself. If the parent can't unpickle it, the parent raises a clear `TypeError`.
  - `_worker()` wraps every exception in a `_RunError`, including `KeyboardInterrupt` and `SystemExit`. The parent re-raises the original exception, or raises a `RuntimeError` with the original's description if the original won't unpickle.
- **Picklability:** `_pickle()` pickles the problem once, before any pool exists, and raises a clear `TypeError` if it can't. Each worker unpickles the problem itself, so under spawn or forkserver, a function the worker can't import (such as one defined in Jupyter) raises a clear `TypeError` instead of `BrokenProcessPool`.
- **No multiprocessing objects at import time.** Creating one fixes the start method, and a later `set_start_method()` then raises. `_stop_flag` is `None` in the parent, and the serial path never touches it.
- **Windows:** `_MAX_PROCESSES` caps the pool at 61, the executor's limit there.

## Tests
- Where things are tested:
  - `tests/test_variables.py`: the variables.
  - `tests/test_search.py`: a single run (operators, memory, Deb ordering, history).
  - `tests/test_api.py`: `harmony_search()` (validation, seeding, results, pools, `_worker()`, exports).
  - `tests/test_examples.py`: imports each example without running its `__main__` block and does a short search. So every example must define module-level `fitness`, `variables` and a `settings` dict, plus `violation` if it's constrained. `settings` must not include `num_runs`, and the search must stay under `if __name__ == '__main__':`.
- Anything that crosses a process boundary goes in `tests/helpers.py`, imported as `from helpers import ...`. pytest's `pythonpath = ["tests"]` makes that work, while functions defined in test files can't be pickled for spawn/forkserver workers. Forkserver is the Linux default from 3.14.
- Make randomness deterministic by passing `_run(..., rng=helpers.ScriptedRandom(...))`, not by monkeypatching. An unscripted draw raises `StopIteration`. Setting `hmcr` or `par` to 0 or 1 makes those branches deterministic with no script at all.
- Pool logic is tested in-process, because coverage doesn't follow worker processes.
  - Get the module with `importlib.import_module('pyharmonysearch.search')`, then monkeypatch `ProcessPoolExecutor` and `as_completed` (the `fake_executor` fixture), `_run`, `_worker` or `os.process_cpu_count` on it.
  - `FakeExecutor` runs each task when its result is awaited, last task first, so results arrive out of order.
  - An autouse fixture gives each test a fresh `_stop_flag`.
- Real-process tests (a dead worker, Ctrl+C, an early failure stopping a slow run) run in a subprocess with a timeout, so a regression fails instead of hanging the suite.

## Style
- Ruff (120 columns, single quotes) is configured in `pyproject.toml`. There's no `ruff format` check.
- Every `.py` file starts with the Triad National Security BSD license header, after the shebang in `examples/`.
- Comment what isn't obvious from the code, and why. Readers are often learning HS.

## Releases
- `CHANGES.md` lists user-visible changes and doesn't mention README edits.
- To release:
  1. Set `version` in `pyproject.toml`.
  2. Date the CHANGES.md heading.
  3. Push a `vX.Y.Z` tag.

  The publish workflow checks that the tag matches the version, then takes the release notes from that version's CHANGES.md section.
- Adding or dropping a Python version means updating `requires-python`, the classifiers, the CI matrix (`.github/workflows/tests.yml`, Ubuntu only) and the README's REQUIREMENTS line.
