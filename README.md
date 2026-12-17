# pyHarmonySearch

[![Tests](https://github.com/lanl/pyHarmonySearch/actions/workflows/tests.yml/badge.svg)](https://github.com/lanl/pyHarmonySearch/actions/workflows/tests.yml)

## LICENSE
This software is licensed under the [BSD 3-Clause License](https://opensource.org/licenses/BSD-3-Clause). Please refer to the separate [LICENSE](LICENSE) file for the exact text of the license. You are obligated to give attribution if you use this code.

## ABOUT
pyHarmonySearch is a pure Python implementation of the harmony search (HS) global optimization algorithm. HS is a metaheuristic search algorithm that, similar to simulated annealing, tabu, and evolutionary searches, is based on real-world phenomena. Specifically, HS mimics a jazz band improvising together. Courtesy [Wikipedia](https://en.wikipedia.org/wiki/Harmony_search):

> In the HS algorithm, each musician (= decision variable) plays (= generates) a note (= a value) for finding a best harmony (= global optimum) all together.

pyHarmonySearch supports continuous, discrete, and fixed variables and constraints, and can run independent searches in parallel using [Python's multiprocessing module](https://docs.python.org/3/library/multiprocessing.html).

## HOW HARMONY SEARCH WORKS
HS keeps a *harmony memory* of the `hms` best solutions (*harmonies*) found so far. It starts with `hms` random harmonies, then *improvises* a new harmony `max_imp` times. Each value of a new harmony is chosen separately, in one of two ways:

1. **Memory consideration**, with probability `hmcr`: copy the variable's value from a randomly chosen harmony in memory. Each variable can come from a different harmony, so a new harmony recombines values from across the memory. Then, with probability `par`, **pitch adjustment** moves the copied value a little: a `Continuous` value moves toward a randomly chosen bound by a random fraction, up to `mpap`, of its distance to that bound, and a `Discrete` value moves 1 to `mpai` positions along its list of values.
1. **Random selection**, otherwise (probability `1 - hmcr`): draw a value uniformly from the variable's interval or list of values.

A `Fixed` variable always keeps its value. If the new harmony is better than the worst one in memory (with constraints, see [Constraints](#constraints) for what "better" means), and isn't already in memory, it replaces the worst one. After `max_imp` improvisations, the best harmony in memory is the result.

The settings trade *exploration* (trying new regions) against *exploitation* (refining what's in memory):

* `hms`: a larger memory holds more varied values, so it's less likely to converge early on a local optimum, but it converges more slowly.
* `hmcr`: a high rate builds new harmonies from memory and converges quickly; a lower rate adds more random values, which can escape a local optimum but slows convergence. Each value is chosen separately, so with 10 variables and `hmcr = 0.9`, about 65% (1 - 0.9^10) of new harmonies have at least one random value.
* `par`: a higher rate fine-tunes values from memory more often, but too high a rate keeps disturbing good values. In the knapsack example, a pitch adjustment flips an item in or out, so a low `par` works best.
* `mpap` and `mpai`: the size of pitch adjustments. Large moves explore around memory values; small ones refine them. A continuous move is a fraction of the distance to a bound, not to the optimum, so it doesn't shrink as the search converges, and wider bounds mean larger moves. HS therefore finds the region of a continuous optimum quickly but refines it slowly: with a large `mpap` and wide bounds, often to only 2 or 3 decimal places. A smaller `mpap` refines better but moves through the range more slowly. In the 2-D examples, `mpap = 0.25` gets within about 0.01 of the optimum and `mpap = 0.01` within about 1e-5. In the Rastrigin example, the default 0.1 keeps knocking values out of the global minimum's narrow basin, and 0.02 lets them settle.
* `max_imp`: the budget. More improvisations give better results, with diminishing returns. When runs can stall in a local optimum, several independent runs (`num_runs`) can be a better use of the budget than one long run.

## REQUIREMENTS
This code does not rely on any third-party software. It only requires Python 3.11 or higher.

## INSTALL
pyHarmonySearch is available on PyPI at https://pypi.org/project/pyHarmonySearch/.

Install using [pip](https://pip.pypa.io/):

```bash
pip install pyHarmonySearch
```

Install from source:

```bash
pip install .
```

## USING THIS CODE
Describe the problem with a fitness function and a list of variables, then pass them to `harmony_search()`:

```python
from pyharmonysearch import Continuous, Discrete, harmony_search


def fitness(values):
    x, y = values
    return (x - 1) ** 2 + (y + 2) ** 2


result = harmony_search(fitness, [Continuous(-10, 10), Discrete(range(-10, 11))], seed=0)
print(result.best.values, result.best.fitness)
```

`fitness` receives a tuple with one value per variable and returns a number. `harmony_search()` minimizes it by default; pass `maximize=True` to maximize it instead. Fitness must be a real number and not NaN. Infinite values are allowed.

### Variables
* `Continuous(lower, upper)`: a real number in the closed interval [`lower`, `upper`]. Both bounds, and `upper - lower`, must be finite.
* `Discrete(values)`: one of a sequence of unique, hashable values, such as allowed plate thicknesses or categories. The order of the values defines which values are neighbors for pitch adjustment. For an integer variable, use `Discrete(range(lower, upper + 1))`; a `range` isn't copied, so it can have up to `sys.maxsize` values. With unordered categories (for example, colors), neighbors are just whichever values are next to each other in the list.
* `Fixed(value)`: a variable held at one value, to hold a parameter constant without changing the fitness function. Use an immutable value.

For other scales or distributions, transform the value inside `fitness`. For example, to search a learning rate from 1e-5 to 1 on a log scale, use `Continuous(-5, 0)` and compute `10 ** x` in `fitness`.

### Settings
All settings are keyword arguments. They're problem-specific: the defaults are common starting points from the literature, not tuned values, and the examples use quite different ones.

| Setting | Default | Meaning |
| --- | --- | --- |
| `hms` | 30 | Harmony memory size: how many harmonies are kept in memory. |
| `hmcr` | 0.9 | Harmony memory considering rate: the probability of taking each value from memory rather than choosing it at random. |
| `par` | 0.3 | Pitch adjusting rate: the probability of adjusting a value taken from memory. |
| `mpap` | 0.1 | Maximum pitch adjustment proportion: the most a `Continuous` value can move, as a proportion of its distance to the bound it moves toward. Between 0 and 1. |
| `mpai` | 1 | Maximum pitch adjustment index: the most positions a `Discrete` value can move. An adjusted value always moves at least one position, unless `mpai` is 0 or there's only one value. |
| `max_imp` | 10,000 | Maximum improvisations: how many new harmonies each run generates. This is the stopping criterion. Each run makes `hms + max_imp` fitness evaluations, counting the initial harmony memory. |

`initial_harmonies` optionally gives the starting memory instead of random harmonies: exactly `hms` rows, each with one valid value per variable. For example, `[harmony.values for harmony in run.memory]` resumes from a previous run's final memory. A `Discrete` value that equals one of the values is stored as that value, so `Discrete((0, 1, 2))` stores `1.0` as `1`, but `Discrete(range(3))` accepts only integers and rejects `1.0`.

Invalid arguments raise `TypeError` or `ValueError` before any search starts. During a search, `fitness` or `violation` returning something that isn't a number raises `TypeError`, and a NaN fitness or a negative or NaN violation raises `ValueError`. With more than one process, the first run to fail stops the others, each at its next call to `fitness`, and a worker process that ends unexpectedly (for example, killed by the operating system for using too much memory) raises `concurrent.futures.process.BrokenProcessPool`.

### Runs, processes, and seeds
HS is stochastic, so different runs can find different results. `num_runs` (default 1) sets how many independent searches to run; `result.best` is the best across all of them.

`num_processes` sets how many processes the runs are spread across. By default it's one per available CPU, capped at `num_runs`, so the default single run happens in the current process.

> [!IMPORTANT]
> With more than one process, the runs happen in worker processes, on a [`ProcessPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor). Then `fitness`, `violation`, and the variables must be picklable (define the functions at the top level of a module, not as lambdas or nested functions; otherwise `harmony_search()` raises `TypeError` before starting any processes), and in a script, the call to `harmony_search()` must be under `if __name__ == '__main__':`. This is required under the spawn and forkserver start methods: spawn is the default on macOS and Windows, and forkserver is the default on Linux from Python 3.14. Under those start methods, the worker processes also have to import the functions by name, so functions defined under `if __name__ == '__main__':`, in a Jupyter notebook or the REPL, or in a script piped to `python` on stdin don't work; put them at the top level of a module, or pass `num_processes=1`. Pass `num_processes=1` to run everything in the current process, for example to use a lambda or when `fitness` uses multiprocessing itself.

`seed`, an int >= 0, makes a search reproducible. Each run has its own random number generator: run 0 is seeded with `seed` itself and the other runs with seeds derived from it, so the same seed gives the same result whatever `num_processes` is. Without a seed, one is chosen at random and recorded in `result.seed`. Each run's seed is in `run.seed`, and `harmony_search(..., seed=run.seed, num_runs=1)` with the same problem and settings repeats that run exactly. The global `random` module isn't used or changed.

### Constraints
For a constrained problem, pass a `violation` function. It receives the same tuple as `fitness` and returns how much the harmony violates the constraints, as a number >= 0, where 0 means feasible. A common choice is the sum of each constraint's violation: for a constraint `g(x) <= 0`, add `max(0, g(x))`.

Harmonies are then compared with Deb's feasibility rules (Deb, 2000), which need no penalty constant:

1. A feasible harmony beats an infeasible one, whatever their fitness.
1. Between two feasible harmonies, the one with the better fitness wins.
1. Between two infeasible harmonies, the one with the smaller violation wins.

HS only ever asks whether a new harmony is better than the worst one in memory, so these rules plug straight into it. Unlike a penalty added to the fitness, there's no constant to choose: one too small lets infeasible harmonies win, and one too large flattens the fitness landscape. You do still need to scale the constraints so that none dominates the sum. In the pressure vessel example, the volume constraint is in cubic inches, so it and the length constraint are divided by their limits first.

When two infeasible harmonies have exactly the same violation, Deb's rules treat them as equal; here, fitness breaks the tie. A penalty inside `fitness` still works if you prefer one.

`fitness` is always called first, then `violation`, on the same tuple. If both need the same expensive computation, cache it, for example with `functools.lru_cache(maxsize=1)`:

```python
from functools import lru_cache


@lru_cache(maxsize=1)
def simulate(values):
    ...  # an expensive computation that returns (cost, constraint_values)


def fitness(values):
    return simulate(values)[0]


def violation(values):
    return sum(max(0, g) for g in simulate(values)[1])
```

### Results
`harmony_search()` returns a `Result`:

* `best`: the best `Harmony` across all runs.
* `runs`: one `Run` per run, in order.
* `seed`: the seed used.
* `elapsed_time`: a `datetime.timedelta`. It's ignored when comparing results, so two searches with the same seed compare equal.

Each `Run` has:

* `best`: its best `Harmony`.
* `memory`: its final harmony memory, a tuple of `hms` harmonies.
* `history`: snapshots of its memory, before the first improvisation and then after every `hms` improvisations, so `history[g]` is the memory after `g * hms` improvisations. A final partial batch isn't snapshotted.
* `seed`: its seed.

A `Harmony` is a named tuple of `values` (a tuple with one value per variable), `fitness`, and `violation` (0 without a `violation` function), with a `feasible` property. Results are immutable, and history snapshots share `Harmony` objects rather than copying them.

### Migrating from 1.x
Version 2.0 replaced the `ObjectiveFunctionInterface` class with a fitness function, a list of variables, and keyword arguments. 1.x is no longer maintained. To keep using it, pin it with `pip install "pyharmonysearch<2"`; its source is under the [v1.5.0 tag](https://github.com/lanl/pyHarmonySearch/tree/v1.5.0).

| 1.x | 2.0 |
| --- | --- |
| Subclass `ObjectiveFunctionInterface` | Pass `fitness` and `variables` to `harmony_search()` |
| `get_fitness(vector)` | `fitness(values)`, which receives a tuple |
| `get_lower_bound(i)`, `get_upper_bound(i)`, and `get_value(i)` for a continuous variable | `Continuous(lower, upper)` |
| `is_discrete(i)`, `get_value(i, j)`, `get_index(i, v)`, `get_num_discrete_values(i)` | `Discrete(values)` |
| `is_variable(i)` returning `False` | `Fixed(value)` |
| `get_hms()`, `get_hmcr()`, `get_par()`, `get_mpap()`, `get_mpai()`, `get_max_imp()` | Keyword arguments `hms`, `hmcr`, `par`, `mpap`, `mpai`, `max_imp` |
| `maximize()` | `maximize=True`. The default is now to minimize. |
| `use_random_seed()`, `get_random_seed()` | `seed=` |
| `harmony_search(obj_fun, num_processes, num_iterations)` | `harmony_search(fitness, variables, num_runs=..., num_processes=...)` |
| `harmony_search_serial(obj_fun, num_iterations)` | `num_processes=1` |
| `HarmonySearch(obj_fun).run()` | `harmony_search(fitness, variables, num_processes=1)` |
| `get_num_parameters()` | The length of `variables` |
| A penalty in `get_fitness()` | `violation=` (a penalty still works) |
| `results.best_harmony`, `results.best_fitness` | `result.best.values`, `result.best.fitness` |
| `results.harmony_memories[k]` | `result.runs[k].memory` |
| `results.harmony_histories[k][g]['harmonies']` | `result.runs[k].history[g]` |
| Memory entries are `(harmony, fitness)` pairs | Memory entries are `Harmony` named tuples with three fields, so `for values, fitness in run.memory` no longer works; use `harmony.values` and `harmony.fitness` |
| `initial_harmonies` values aren't checked | Each value must be valid for its variable, or `harmony_search()` raises before any run starts |

To support both versions, check the installed version with `importlib.metadata.version('pyharmonysearch')`, or catch the `ImportError` that `from pyharmonysearch import ObjectiveFunctionInterface` raises in 2.0. (`hasattr()` also raises that `ImportError`, so it doesn't work for this.)

Seeded results differ from 1.x when there's more than one run (1.x repeated the same run in each), with `Fixed` variables, or when 1.x's `get_value()` drew random numbers in a different way. Otherwise, `seed=s` repeats a 1.5.0 run that called `random.seed(s)`.

## EXAMPLES
Each example is a standalone script that defines a module-level `fitness` function, its `variables`, a `settings` dict (and `violation` where there are constraints), runs HS, and prints the result. The comment at the top of each describes the problem and its known optimum. Most do several runs on every CPU and take a few seconds or more, depending on how many CPUs there are; 2-D_continuous_seed.py is a single seeded run. Run them from the `examples/` directory after installing:

```console
> ./2-D_continuous_seed.py
Elapsed time: 0:00:00.166832
Best harmony: (0.027035817109283933, -0.9950109785422445)
Best fitness: 3.9992441742581275
```

### Feature demonstrations
These examples use simple problems to show one feature of the API at a time. The first four are variations on each other that maximize -(x^2 + (y+1)^2) + 4, whose maximum is 4 at (0, -1).

| Example | Demonstrates |
| --- | --- |
| [2-D_continuous_seed.py](examples/2-D_continuous_seed.py) | Continuous variables and a seed for reproducible results. |
| [2-D_discrete_x.py](examples/2-D_discrete_x.py) | A discrete variable (x is an integer from -100 to 100) alongside a continuous one. |
| [2-D_continuous_fixed_x.py](examples/2-D_continuous_fixed_x.py) | A fixed variable: x is held at 0.5, so the maximum becomes 3.75 at (0.5, -1). |
| [2-D_continuous_specified_initial_harmonies.py](examples/2-D_continuous_specified_initial_harmonies.py) | Specifying the initial harmonies. |
| [5-D_linear_system.py](examples/5-D_linear_system.py) | Minimization: stochastically solving a 5-D linear system of equations (fitness 0 at the exact solution). |
| [7-D_map_coloring.py](examples/7-D_map_coloring.py) | Discrete variables with non-numeric values (coloring a map of Australia with three colors so no neighbors match), and running several quick searches in-process with `num_processes=1`. |

### Problems from the literature
These examples solve well-known optimization problems with known optima, so you can judge how close HS gets.

| Example | Problem | Known optimum | Demonstrates |
| --- | --- | --- | --- |
| [4-D_pressure_vessel.py](examples/4-D_pressure_vessel.py) | Pressure vessel design: choose a cylindrical vessel's plate thicknesses, radius, and length to minimize its manufacturing cost. | About 6059.71 (best known) | Mixed discrete and continuous variables, inequality constraints handled with `violation`, taking the best of many runs, and repeating the best run from its `seed`. |
| [N-D_rastrigin.py](examples/N-D_rastrigin.py) | The Rastrigin function: a bowl covered in many local minima, a standard benchmark for global optimizers. | 0 at the origin | A configurable number of dimensions, tuning `mpap` so values settle in the global minimum's narrow basin, and printing convergence from a run's `history`. |
| [15-D_knapsack.py](examples/15-D_knapsack.py) | 0/1 knapsack: pick the items with the largest total profit that fit within a weight capacity. | 1458 (weight 749) | A purely discrete (binary) problem with a capacity constraint handled with `violation`. |

## TESTING
Install the development dependencies, then run the linter and the tests (which require 100% branch coverage) from the repository root:

```bash
pip install -e ".[dev]"
ruff check
pytest
```

## REFERENCES
[Neat Algorithms - Harmony Search](https://web.archive.org/web/20210805035109/http://harry.me/blog/2011/07/05/neat-algorithms-harmony-search/) (archived) provides a simple introduction on how HS works. Also, see the [HS Wikipedia entry](https://en.wikipedia.org/wiki/Harmony_search).

HS was first introduced by Geem et al. in 2001:

Z. W. Geem, J. H. Kim, and G. V. Loganathan, "A New Heuristic Optimization Algorithm: Harmony Search," Simulation, vol. 76, no. 2, pp. 60–68, Feb. 2001. [doi:10.1177/003754970107600201](https://doi.org/10.1177/003754970107600201)

Constraints are handled with Deb's feasibility rules (see [Constraints](#constraints)):

K. Deb, "An efficient constraint handling method for genetic algorithms," Computer Methods in Applied Mechanics and Engineering, vol. 186, no. 2–4, pp. 311–338, Jun. 2000. [doi:10.1016/S0045-7825(99)00389-8](https://doi.org/10.1016/S0045-7825(99)00389-8)

The problems in the [literature examples](#problems-from-the-literature) and the map-coloring example come from:

* E. Sandgren, "Nonlinear Integer and Discrete Programming in Mechanical Design Optimization," Journal of Mechanical Design, vol. 112, no. 2, pp. 223–229, Jun. 1990. [doi:10.1115/1.2912596](https://doi.org/10.1115/1.2912596) (pressure vessel)
* K. S. Lee and Z. W. Geem, "A new meta-heuristic algorithm for continuous engineering optimization: harmony search theory and practice," Computer Methods in Applied Mechanics and Engineering, vol. 194, no. 36–38, pp. 3902–3933, Sep. 2005. [doi:10.1016/j.cma.2004.09.007](https://doi.org/10.1016/j.cma.2004.09.007) (pressure vessel solved with HS; the best known cost of about 6059.71 comes from later work)
* H. Mühlenbein, M. Schomisch, and J. Born, "The parallel genetic algorithm as function optimizer," Parallel Computing, vol. 17, no. 6–7, pp. 619–632, Sep. 1991. [doi:10.1016/S0167-8191(05)80052-3](https://doi.org/10.1016/S0167-8191(05)80052-3) (generalized Rastrigin function)
* J. Burkardt, [KNAPSACK_01: Data for the 01 Knapsack Problem](https://people.sc.fsu.edu/~jburkardt/datasets/knapsack_01/knapsack_01.html) (instance P07, from Kreher and Stinson)
* S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 3rd ed., Prentice Hall, 2010, Section 6.1 (map coloring of Australia)

Some modifications and improvements have been suggested to the original algorithm. None of these are implemented here. This package implements the original algorithm's structure (harmony memory, memory consideration, pitch adjustment, and replacing the worst harmony), with some choices of its own where the 2001 paper is silent or simpler: discrete pitch adjustment can move up to `mpai` values (the paper moves to a neighboring value) and moves inward from the first or last value; continuous pitch adjustment moves a value by up to `mpap` of its distance to a bound; a new harmony whose values are identical to one already in memory is not added again; and constraints are handled with Deb's feasibility rules, which the 2001 paper doesn't address.

* Z. W. Geem, "Improved Harmony Search from Ensemble of Music Players," in Knowledge-Based Intelligent Information and Engineering Systems (KES 2006), Lecture Notes in Computer Science, vol. 4252, B. Gabrys, R. J. Howlett, and L. C. Jain, Eds. Springer, 2006, pp. 86–93. [doi:10.1007/11892960_11](https://doi.org/10.1007/11892960_11)
* M. Mahdavi, M. Fesanghary, and E. Damangir, "An improved harmony search algorithm for solving optimization problems," Applied Mathematics and Computation, vol. 188, no. 2, pp. 1567–1579, May 2007. [doi:10.1016/j.amc.2006.11.033](https://doi.org/10.1016/j.amc.2006.11.033)
* M. G. H. Omran and M. Mahdavi, "Global-best harmony search," Applied Mathematics and Computation, vol. 198, no. 2, pp. 643–656, May 2008. [doi:10.1016/j.amc.2007.09.004](https://doi.org/10.1016/j.amc.2007.09.004)
* Z. W. Geem and K.-B. Sim, "Parameter-setting-free harmony search algorithm," Applied Mathematics and Computation, vol. 217, no. 8, pp. 3881–3889, Dec. 2010. [doi:10.1016/j.amc.2010.09.049](https://doi.org/10.1016/j.amc.2010.09.049)

## DIFFERENCES
Another Python optimization package that implements HS:

* [pygmo](https://github.com/esa/pygmo2)

pyHarmonySearch differs from other optimization packages in that it relies on no third-party software. It is simple and easy-to-use standalone Python code. The primary reason I developed this was because I got tired of having to compile and maintain my own third-party packages on a machine running several-year-old software for which I have only user-level access. SciPy is particularly nasty to build, and many scientific packages rely on it. I skirted this issue by implementing HS myself from scratch.
