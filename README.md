# pyHarmonySearch

[![Tests](https://github.com/lanl/pyHarmonySearch/actions/workflows/tests.yml/badge.svg)](https://github.com/lanl/pyHarmonySearch/actions/workflows/tests.yml)

## LICENSE
This software is licensed under the [BSD 3-Clause License](https://opensource.org/licenses/BSD-3-Clause). Please refer to the separate [LICENSE](LICENSE) file for the exact text of the license. You are obligated to give attribution if you use this code.

## ABOUT
pyHarmonySearch is a pure Python implementation of harmony search (HS), a global optimization metaheuristic that mimics a jazz band improvising together: each musician (a decision variable) plays a note (a value), and together they search for the best harmony (the global optimum).

It supports continuous, discrete, and fixed variables, handles constraints with Deb's feasibility rules, and can run independent searches in parallel processes.

## INSTALL
pyHarmonySearch requires Python 3.11 or higher and no third-party software. Install it from [PyPI](https://pypi.org/project/pyHarmonySearch/) with [pip](https://pip.pypa.io/):

```bash
pip install pyHarmonySearch
```

or from source with `pip install .`.

## HOW HARMONY SEARCH WORKS
HS keeps a *harmony memory* of the `hms` best solutions (*harmonies*) found so far. It starts with `hms` random harmonies, then *improvises* a new harmony `max_imp` times. Each value of a new harmony is chosen separately, in one of two ways:

1. **Memory consideration**, with probability `hmcr`: copy the variable's value from a randomly chosen harmony in memory. Each variable can come from a different harmony, so a new harmony recombines values from across the memory. Then, with probability `par`, **pitch adjustment** moves the copied value a little: a `Continuous` value moves toward a randomly chosen bound by a random fraction, up to `mpap`, of its distance to that bound, and a `Discrete` value moves 1 to `mpai` positions along its list of values.
1. **Random selection**, otherwise (probability `1 - hmcr`): draw a value uniformly from the variable's interval or list of values.

A `Fixed` variable always keeps its value. If the new harmony is better than the worst one in memory (see [Constraints](#constraints) for what "better" means with constraints), and isn't already in memory, it replaces the worst one. After `max_imp` improvisations, the best harmony in memory is the result.

Where the 2001 paper is silent or simpler, this package makes its own choices:

* A `Discrete` value can move up to `mpai` positions (the paper moves to a neighboring value), and moves inward from the first or last value.
* A `Continuous` value moves by up to `mpap` of its distance to a bound.
* A new harmony whose values are already in memory isn't added again.
* Constraints are handled with Deb's feasibility rules, which the paper doesn't address.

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

`fitness` receives a tuple with one value per variable and returns a real number (infinite values are allowed; NaN isn't). `harmony_search()` minimizes it; pass `maximize=True` to maximize it. `help(harmony_search)` describes every argument.

### Variables
* `Continuous(lower, upper)`: a real number in the closed interval [`lower`, `upper`]. Both bounds, and `upper - lower`, must be finite.
* `Discrete(values)`: one of a sequence of unique, hashable values, such as allowed plate thicknesses or categories. Pitch adjustment moves to nearby positions in the sequence, so the order matters; unordered categories (such as colors) just get the order you list them in. For an integer variable, use `Discrete(range(lower, upper + 1))`; a `range` isn't copied, so it can be huge.
* `Fixed(value)`: a variable held at one value, to hold a parameter constant without changing the fitness function. The value should be immutable.

For other scales or distributions, transform the value inside `fitness`. For example, to search a learning rate from 1e-5 to 1 on a log scale, use `Continuous(-5, 0)` and compute `10 ** x` in `fitness`.

### Settings
All arguments after `variables` are keyword arguments. Besides the settings below, they're `maximize`, `violation` ([Constraints](#constraints)), `num_runs`, `num_processes`, `seed` ([Runs, processes, and seeds](#runs-processes-and-seeds)), and `initial_harmonies` (below). The settings are problem-specific: the defaults are common starting points from the literature, not tuned values, and the examples use quite different ones.

| Setting | Default | Meaning |
| --- | --- | --- |
| `hms` | 30 | Harmony memory size: how many harmonies are kept in memory. An int >= 1. |
| `hmcr` | 0.9 | Harmony memory considering rate: the probability of taking each value from memory rather than choosing it at random. Between 0 and 1. |
| `par` | 0.3 | Pitch adjusting rate: the probability of adjusting a value taken from memory. Between 0 and 1. |
| `mpap` | 0.1 | Maximum pitch adjustment proportion: the most a `Continuous` value can move, as a proportion of its distance to the bound it moves toward. Between 0 and 1. |
| `mpai` | 1 | Maximum pitch adjustment index: the most positions a `Discrete` value can move. An adjusted value always moves at least one position, unless `mpai` is 0 or there's only one value. An int >= 0. |
| `max_imp` | 10,000 | Maximum improvisations: how many new harmonies each run generates. This is the stopping criterion. Each run makes `hms + max_imp` fitness evaluations, counting the initial harmony memory. An int >= 0. |

`initial_harmonies` optionally gives the starting memory instead of random harmonies: exactly `hms` rows, each with one valid value per variable. For example, `[harmony.values for harmony in run.memory]` resumes from a previous run's final memory. For a `Discrete` over a `range`, the values must be ints (`1.0` is rejected).

**Tuning.** The settings trade *exploration* (trying new regions) against *exploitation* (refining what's in memory):

* `hms`: a larger memory holds more varied values, so it's less likely to converge early on a local optimum, but it converges more slowly.
* `hmcr`: a high rate builds new harmonies from memory and converges quickly; a lower rate adds more random values, which can escape a local optimum but slows convergence. Each value is chosen separately, so with 10 variables and `hmcr = 0.9`, about 65% (1 - 0.9^10) of new harmonies have at least one random value.
* `par`: a higher rate fine-tunes values from memory more often, but too high a rate keeps disturbing good values. In the knapsack example, a pitch adjustment flips an item in or out, so a low `par` works best.
* `mpap` and `mpai`: the size of pitch adjustments. Large moves explore around memory values; small ones refine them. A continuous move is a fraction of the distance to a bound, not to the optimum, so it doesn't shrink as the search converges: HS finds the region of a continuous optimum quickly but refines it slowly. A smaller `mpap` refines better but moves through the range more slowly. In the 2-D examples, `mpap = 0.25` gets within about 0.01 of the best fitness and `mpap = 0.01` within about 1e-5. In the Rastrigin example, the default 0.1 keeps knocking values out of the global minimum's narrow basin, and 0.02 lets them settle.
* `max_imp`: the budget. More improvisations give better results, with diminishing returns. When runs can stall in a local optimum, several independent runs (`num_runs`) can be a better use of the budget than one long run.

### Runs, processes, and seeds
HS is stochastic, so different runs can find different results. `num_runs` (default 1) sets how many independent searches to run; `result.best` is the best across all of them.

`num_processes` sets how many processes the runs are spread across. By default it's one per available CPU. It's always capped at `num_runs` (and at 61 on Windows), so the default single run happens in the current process.

> [!IMPORTANT]
> With more than one process, runs happen in worker processes on a [`ProcessPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor), so `fitness`, `violation`, and the variables must be picklable: define the functions at the top level of a module, not as lambdas or nested functions. Under the spawn and forkserver start methods (the defaults on macOS and Windows, and on Linux from Python 3.14), also:
> * the workers import the functions by name, so functions defined under `if __name__ == '__main__':`, in a Jupyter notebook or the REPL, or in a script piped to `python` on stdin don't work;
> * in a script, the call to `harmony_search()` must be under `if __name__ == '__main__':`.
>
> If a function can't be pickled or imported, `harmony_search()` raises `TypeError`. Pass `num_processes=1` to run everything in the current process and avoid all of this, for example to use a lambda, or when `fitness` does its own parallel work.

`seed`, an int >= 0, makes a search reproducible, whatever `num_processes` is: each run has its own random number generator, seeded from `seed` (run 0 with `seed` itself), and the global `random` module isn't used or changed. Without a seed, one is chosen at random. The search's seed is recorded in `result.seed` and each run's in `run.seed`, so `harmony_search(..., seed=run.seed, num_runs=1)` with the same problem and settings repeats that run exactly.

### Constraints
For a constrained problem, pass a `violation` function. It receives the same tuple as `fitness` and returns how much the harmony violates the constraints, as a number >= 0, where 0 means feasible. A common choice is the sum of each constraint's violation: for a constraint `g(x) <= 0`, add `max(0, g(x))`.

Harmonies are then compared with Deb's feasibility rules (Deb, 2000):

1. A feasible harmony beats an infeasible one, whatever their fitness.
1. Between two feasible harmonies, the one with the better fitness wins.
1. Between two infeasible harmonies, the one with the smaller violation wins. Deb's rules treat an exact tie as equal; here, fitness breaks it.

HS only ever asks whether a new harmony is better than the worst one in memory, so these rules plug straight into it. Unlike a penalty added to the fitness, they need no penalty constant, which is hard to choose: too small lets infeasible harmonies win, and too large flattens the fitness landscape. (A penalty inside `fitness` still works if you prefer one.) You do still need to scale the constraints so that none dominates the sum: the pressure vessel example divides its volume constraint (in cubic inches) and its length constraint by their limits.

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

A `Harmony` is a named tuple of `values` (a tuple with one value per variable), `fitness`, and `violation` (0 without a `violation` function), with a `feasible` property. Results are immutable.

### Errors
Invalid arguments raise `TypeError` or `ValueError` before any search starts. During a search, `fitness` or `violation` returning something that isn't a number raises `TypeError`, and a NaN fitness or a negative or NaN violation raises `ValueError`. With more than one process, the first run to fail stops the others, each at its next call to `fitness`, and a worker process that ends unexpectedly (for example, killed for using too much memory) raises `concurrent.futures.process.BrokenProcessPool`.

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
| `maximize()` | `maximize=True` (without it, `harmony_search()` minimizes) |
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

To support both versions, check the installed version with `importlib.metadata.version('pyharmonysearch')`, or catch the `ImportError` that `from pyharmonysearch import ObjectiveFunctionInterface` raises in 2.0. Don't test with `hasattr()`: it raises the same `ImportError`.

`seed=s` repeats a 1.5.0 run that called `random.seed(s)`, except with more than one run (1.x repeated the same run in each), with `Fixed` variables, or if 1.x's `get_value()` didn't draw with `random.uniform(lower, upper)` and `random.randint(0, n - 1)`, as the 1.x examples did.

## EXAMPLES
Each example is a standalone script whose opening comment describes the problem and its known optimum and explains each setting that isn't a default. Most do several runs on every CPU and take a few seconds; 2-D_continuous_seed.py is a single seeded run. Run them from the `examples/` directory after installing:

```console
$ ./2-D_continuous_seed.py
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
[Neat Algorithms - Harmony Search](https://web.archive.org/web/20210805035109/http://harry.me/blog/2011/07/05/neat-algorithms-harmony-search/) (archived) provides a simple introduction on how HS works. Also, see [Wikipedia's section on HS](https://en.wikipedia.org/wiki/List_of_metaphor-based_metaheuristics#Harmony_search_(HS)_(Geem,_Kim_&_Loganathan,_2001)).

HS was first introduced by Geem et al. in 2001:

Z. W. Geem, J. H. Kim, and G. V. Loganathan, "A New Heuristic Optimization Algorithm: Harmony Search," Simulation, vol. 76, no. 2, pp. 60–68, Feb. 2001. [doi:10.1177/003754970107600201](https://doi.org/10.1177/003754970107600201)

Constraints are handled with Deb's feasibility rules (see [Constraints](#constraints)):

K. Deb, "An efficient constraint handling method for genetic algorithms," Computer Methods in Applied Mechanics and Engineering, vol. 186, no. 2–4, pp. 311–338, Jun. 2000. [doi:10.1016/S0045-7825(99)00389-8](https://doi.org/10.1016/S0045-7825(99)00389-8)

The problems in the [literature examples](#problems-from-the-literature) and the map-coloring example come from:

* E. Sandgren, "Nonlinear Integer and Discrete Programming in Mechanical Design Optimization," Journal of Mechanical Design, vol. 112, no. 2, pp. 223–229, Jun. 1990. [doi:10.1115/1.2912596](https://doi.org/10.1115/1.2912596) (pressure vessel)
* K. S. Lee and Z. W. Geem, "A new meta-heuristic algorithm for continuous engineering optimization: harmony search theory and practice," Computer Methods in Applied Mechanics and Engineering, vol. 194, no. 36–38, pp. 3902–3933, Sep. 2005. [doi:10.1016/j.cma.2004.09.007](https://doi.org/10.1016/j.cma.2004.09.007) (pressure vessel solved with HS; the best known cost of about 6059.71 comes from later work)
* H. Mühlenbein, M. Schomisch, and J. Born, "The parallel genetic algorithm as function optimizer," Parallel Computing, vol. 17, no. 6–7, pp. 619–632, Sep. 1991. [doi:10.1016/S0167-8191(05)80052-3](https://doi.org/10.1016/S0167-8191(05)80052-3) (generalized Rastrigin function)
* J. Burkardt, [KNAPSACK_01: Data for the 01 Knapsack Problem](https://web.archive.org/web/20210227021549/https://people.sc.fsu.edu/~jburkardt/datasets/knapsack_01/knapsack_01.html) (archived; instance P07, from Kreher and Stinson)
* S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 3rd ed., Prentice Hall, 2010, Section 6.1 (map coloring of Australia)

Many variants of the original algorithm have been proposed; none are implemented here. For example:

* Z. W. Geem, "Improved Harmony Search from Ensemble of Music Players," in Knowledge-Based Intelligent Information and Engineering Systems (KES 2006), Lecture Notes in Computer Science, vol. 4252, B. Gabrys, R. J. Howlett, and L. C. Jain, Eds. Springer, 2006, pp. 86–93. [doi:10.1007/11892960_11](https://doi.org/10.1007/11892960_11)
* M. Mahdavi, M. Fesanghary, and E. Damangir, "An improved harmony search algorithm for solving optimization problems," Applied Mathematics and Computation, vol. 188, no. 2, pp. 1567–1579, May 2007. [doi:10.1016/j.amc.2006.11.033](https://doi.org/10.1016/j.amc.2006.11.033)
* M. G. H. Omran and M. Mahdavi, "Global-best harmony search," Applied Mathematics and Computation, vol. 198, no. 2, pp. 643–656, May 2008. [doi:10.1016/j.amc.2007.09.004](https://doi.org/10.1016/j.amc.2007.09.004)
* Z. W. Geem and K.-B. Sim, "Parameter-setting-free harmony search algorithm," Applied Mathematics and Computation, vol. 217, no. 8, pp. 3881–3889, Dec. 2010. [doi:10.1016/j.amc.2010.09.049](https://doi.org/10.1016/j.amc.2010.09.049)

## ALTERNATIVES
Another Python optimization package that implements HS:

* [pygmo](https://github.com/esa/pygmo2)

pyHarmonySearch differs in that it relies on no third-party software, so it's easy to install and to read. I originally wrote it because building SciPy-dependent packages without admin access on an old machine was painful.
