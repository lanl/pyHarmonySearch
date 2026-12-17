# Changes

## 2.0.0 (unreleased)
Version 2.0 is a redesign with a new API; see "Migrating from 1.x" in the README. 1.x is no longer maintained; pin `pyharmonysearch<2` to keep using it.

Breaking changes:
* Describe a problem with a fitness function and a list of variables (`Continuous(lower, upper)`, `Discrete(values)`, and `Fixed(value)`), and pass the settings (`hms`, `hmcr`, `par`, `mpap`, `mpai`, `max_imp`, `maximize`, `seed`) to `harmony_search()` as keyword arguments. `ObjectiveFunctionInterface` is removed.
* `harmony_search(fitness, variables, ..., num_runs=1, num_processes=None)` replaces `harmony_search(objective_function, num_processes, num_iterations)` and `harmony_search_serial()`. `num_processes` defaults to the number of available CPUs, capped at `num_runs`; with one process, the runs happen in the current process without a pool. `HarmonySearch` is removed.
* The default is to minimize; pass `maximize=True` to maximize.
* Every setting has a default, taken from common starting points in the literature.
* `harmony_search()` returns a `Result` (`best`, `runs`, `seed`, `elapsed_time`) instead of `HarmonySearchResults`. Each `Run` has `best`, `memory`, `history`, and `seed`, and each harmony is a `Harmony` named tuple (`values`, `fitness`, `violation`, and a `feasible` property). Values are tuples. Memory entries are `Harmony` named tuples with three fields instead of `(harmony, fitness)` pairs, so unpacking them into two names no longer works. A history is a tuple of memory snapshots instead of a list of `{'gen': ..., 'harmonies': ...}` dicts.
* Each run has its own random number generator, so runs in one search no longer repeat each other when seeded, and the global `random` module is no longer seeded or used. Seeded results differ from 1.x with more than one run or with fixed variables.
* `initial_harmonies` values are validated: each must be valid for its variable.
* Importing a removed name raises an `ImportError` that explains how to migrate.

New features:
* Add an optional `violation` function for constrained problems. Harmonies are compared with Deb's feasibility rules (a feasible harmony beats an infeasible one, and between infeasible harmonies, the smaller violation wins), so no penalty constant is needed. The pressure vessel and knapsack examples use it instead of a penalty.
* Record the seed of the search and of each run, so any run can be repeated with `harmony_search(..., seed=run.seed, num_runs=1)`. Without a seed, one is chosen at random and recorded.
* Validate every argument before any run starts. During a run, raise `TypeError` if fitness or violation doesn't return a number, and `ValueError` if fitness returns NaN or violation returns a negative or NaN value.
* Raise a clear `TypeError` up front when the problem can't be pickled for a multiprocessing pool (for example, a lambda), instead of failing inside the pool.
* Raise a clear `TypeError` when the pool's worker processes can't import fitness or violation (for example, functions defined in a Jupyter notebook under the spawn or forkserver start method), instead of hanging.
* Run multiple processes on `concurrent.futures.ProcessPoolExecutor` instead of `multiprocessing.Pool`, which could wait forever. A worker process that dies (for example, killed for using too much memory) now raises `concurrent.futures.process.BrokenProcessPool` instead of hanging, and Ctrl+C reliably raises `KeyboardInterrupt`, even during a slow fitness call.
* Raise an error instead of hanging when a run's exception or result can't be sent back from its worker process (for example, a custom exception whose `__init__` takes more than one argument) and when fitness calls `sys.exit()`.
* Stop the other runs as soon as any run fails, instead of waiting for them to finish. Each stops at its next fitness call.
* Respect CPU affinity when choosing the number of processes (Python 3.13+).
* Importing pyharmonysearch no longer creates a multiprocessing object, so `multiprocessing.set_start_method()` can still be called afterward.
* Add type hints and a `py.typed` marker.

Other changes:
* Speed up the search loop about 5 times, and reduce memory use, by caching the worst harmony and sharing harmonies between history snapshots instead of deep-copying them.
* Rewrite the examples and tests for the new API.
* Replace the 5-D linear system example's equations with a well-conditioned system that has the same solution. Harmony search couldn't solve the original system with any settings tried.
* Retune the knapsack example, so that each run finds the optimum about 93% of the time instead of about 50%.
* Retune the 2-D examples, except 2-D_continuous_seed.py, which still reproduces 1.x's result. With a smaller `mpap`, they get within about 1e-5 of the optimum instead of about 0.01.
* Show in the pressure vessel example how to repeat the best run from its seed.
* Add a map-coloring example that uses `Discrete` variables with non-numeric values.

## 1.5.0 (2026-11-02)
* Drop Python 3.10 support and below (EOL).
* Add Python 3.11 through 3.15 classifiers and test against them in CI.
* Move packaging from `setup.py` to `pyproject.toml` (hatchling).
* Add a pytest unit test suite (100% branch coverage) and a GitHub Actions workflow that lints with ruff and runs the tests against every supported Python version (#12).
* Fix every search after a `KeyboardInterrupt` failing in the same process (e.g. a REPL or Jupyter): the global `terminating` flag is now cleared at the start of each search.
* Fix `KeyboardInterrupt` not stopping other workers under the spawn and forkserver start methods (spawn is the default on macOS and Windows; forkserver is the default on Linux from Python 3.14): workers now share the parent's `terminating` Event.
* Terminate the process pool on any exception, not just `KeyboardInterrupt`.
* Fix the discrete example's `get_value` treating index 0 as "no index" (`if j:` instead of `if j is not None:`).
* Make the initial-harmonies example reproducible by seeding before generating the initial harmonies.
* Fix the 5-D example crashing on a machine with a single CPU.
* Deduplicate the result handling shared by `harmony_search()` and `harmony_search_serial()` (no behavior change).
* Add three examples drawn from the optimization literature: pressure vessel design (mixed discrete/continuous variables with constraints), the N-D Rastrigin function (many local minima, with convergence from `harmony_histories`), and a 0/1 knapsack problem (binary variables with a capacity constraint).
* Add a test that runs every example with a reduced improvisation budget, and a convergence test on a problem whose optimum is inside the bounds.
* Discrete pitch adjustment now always moves to a different value (with `mpai = 1`, a neighboring value, as in the original paper). It previously had a chance of drawing a step of zero (1 in `mpai + 1` for an interior value, and half the time or more at the first or last value), so the effective pitch adjusting rate was below `par`: as low as half of `par`, or a quarter at the first or last value, when `mpai` is 1. At the first or last value it now moves inward. Results for problems with discrete variables, including seeded runs, will differ from earlier versions.
* Copy `initial_harmonies` into the harmony memory, so results no longer share lists with the caller or with each other.
* Clarify in the docstrings that each search makes `hms + max_imp` fitness evaluations, that `mpap` should be in [0, 1], and that continuous pitch adjustment and duplicate rejection are this package's own choices.

## 1.4.4 (2022-08-01)
* Drop Python 3.6 support and below (EOL).
* Add newer Python versions.
* Updating project URL (moved from [@gfairchild](https://github.com/gfairchild)'s personal namespace to [@lanl](https://github.com/lanl)'s namespace).
* Add `harmony_search_serial()` for running without multiprocessing. (courtesy @kkew3)
* Re-raise `KeyboardInterrupt` instead of returning `None`. (courtesy @kkew3)

## 1.4.3 (2020-07-27)
* Fixing shallow copy issue of harmony memory (#16).

## 1.4.2 (2020-01-13)
* Fixing inexplicable tab/space issue in PyPI release (#15).

## 1.4.1 (2018-07-11)
* Fixing build/deploy issue.

## 1.4.0 (2018-07-11)
* The initial harmonies can be specified by passing a list of harmonies to `harmony_search()`. (courtesy @szhan)
* `HarmonySearchResults` now also stores the history of harmonies (stored every `n`th fitness evaluations, where `n` is the number of individual solutions) of each run. (courtesy @szhan)

## 1.3.3 (2015-12-05)
* `HarmonySearchResults` now also stores the last complete harmony memory from each run.

## 1.3.2 (2014-11-03)
* For clarity, the harmony memory now remembers `(harmony, fitness)` tuples instead of a single array with the fitness appended to the end.

## 1.3.1 (2014-11-03)
* `HarmonySearchResults` is now a [namedtuple](https://docs.python.org/3/library/collections.html#collections.namedtuple) instead of a class.

## 1.3 (2014-10-30)
* An empty struct-like class, `HarmonySearchResults`, is now used to return search results for more flexibility/clarity.

## 1.2 (2013-10-09)
* pyHarmonySearch is now fully Python 3+ compliant.
* `KeyboardInterrupt` is now properly handled.

## 1.1 (2013-10-04)
* Moving to setuptools (using [ez_setup.py](https://bitbucket.org/pypa/setuptools/downloads/ez_setup.py) to manage it).
* `ObjectiveFunctionInterface` methods now output their name (dynamically generated using [inspect](http://docs.python.org/2/library/inspect.html)) if a `NotImplementedError` is raised.

## 1.0.1 (2013-06-30)
* Fixed a bug in the pitch adjustment step.
* Added a new, more complicated, example that solves a 5-D linear system of equations.

## 1.0 (2013-06-30)
* Refactored code so that HS is now implemented as a class called `HarmonySearch`. A non-class method `harmony_search` is used to call `HarmonySearch` with multiple processes. This now means we can do `from pyharmonysearch import ObjectiveFunctionInterface, harmony_search` when implementing an objective function.
* Added `setup.py` so that pyHS can be installed and imported anywhere.
* Added `CHANGES.md` to track changes. Although development has gone on since 2013-04-17, I will only henceforth track changes.
* Split pyHS code and examples into separate modules.
* Changes to readme to reflect refactoring.
