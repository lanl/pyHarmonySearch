"""
    Copyright (c) 2013, Triad National Security, LLC
    All rights reserved.

    Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
    following conditions are met:

    * Redistributions of source code must retain the above copyright notice, this list of conditions and the following
      disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
      following disclaimer in the documentation and/or other materials provided with the distribution.
    * Neither the name of Triad National Security, LLC nor the names of its contributors may be used to endorse or
      promote products derived from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
    INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
    DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
    SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
    WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

import math
import multiprocessing
import os
import pickle
import secrets
import signal
import sys
import traceback
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import timedelta
from numbers import Integral
from random import Random
from time import perf_counter
from typing import Any, NamedTuple

from .variables import Continuous, Discrete, Fixed, Variable, _check_real

# The most worker processes to start: ProcessPoolExecutor raises ValueError for more than 61 on Windows.
_MAX_PROCESSES = 61 if sys.platform == 'win32' else sys.maxsize

# The stop flag shared by the parent process and its worker processes; see _run_in_processes(). _init_worker() stores
# it here in each worker. It's None in the parent process, and the serial path never uses it.
_stop_flag: Any = None


class Harmony(NamedTuple):

    """
        One solution: a value for each variable, its fitness, and its total constraint violation (0 if feasible, or if
        there's no violation function).
    """

    values: tuple
    fitness: float
    violation: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.violation == 0


@dataclass(frozen=True, slots=True)
class Run:

    """
        The outcome of one independent search.

        best: the best harmony in the final memory.
        memory: the final harmony memory, hms harmonies in no particular order.
        history: snapshots of the memory, taken before the first improvisation (history[0]) and then after every hms
            improvisations. A final partial batch of max_imp % hms improvisations isn't snapshotted, but memory has it.
            Snapshots share Harmony objects rather than copying them.
        seed: the seed of this run's random number generator. harmony_search(..., seed=run.seed, num_runs=1) with the
            same problem and settings repeats this run exactly.
    """

    best: Harmony
    memory: tuple[Harmony, ...]
    history: tuple[tuple[Harmony, ...], ...]
    seed: int


@dataclass(frozen=True, slots=True)
class Result:

    """
        The outcome of harmony_search().

        best: the best harmony across all runs (the first, if runs tie).
        runs: one Run per independent search, in order.
        seed: the seed passed to harmony_search(), or the one generated when none was given. Passing it again with the
            same problem and settings repeats the whole search.
        elapsed_time: the wall-clock time of the search. It's ignored when comparing Results.
    """

    best: Harmony
    runs: tuple[Run, ...]
    seed: int
    elapsed_time: timedelta = field(compare=False)


@dataclass(frozen=True, slots=True)
class _Settings:
    maximize: bool
    hms: int
    hmcr: float
    par: float
    mpap: float
    mpai: int
    max_imp: int


def harmony_search(
    fitness: Callable[[tuple], float],
    variables: Iterable[Variable],
    *,
    maximize: bool = False,
    violation: Callable[[tuple], float] | None = None,
    hms: int = 30,
    hmcr: float = 0.9,
    par: float = 0.3,
    mpap: float = 0.1,
    mpai: int = 1,
    max_imp: int = 10_000,
    num_runs: int = 1,
    num_processes: int | None = None,
    seed: int | None = None,
    initial_harmonies: Iterable[Sequence] | None = None,
) -> Result:
    """
        Run harmony search (HS) num_runs times independently and return the results, including the best harmony found.

        The problem:
            fitness: called with a tuple of values, one per variable; returns the number to minimize (or maximize). It
                must not return NaN.
            variables: a sequence of Continuous, Discrete, and Fixed variables.
            maximize: maximize fitness instead of minimizing it.
            violation: optionally, called with the same tuple, always right after fitness; returns how much the harmony
                violates the constraints, as a number >= 0, with 0 meaning feasible. Harmonies are then compared with
                Deb's feasibility rules: a feasible harmony beats an infeasible one, two feasible harmonies are compared
                by fitness, and two infeasible ones by violation. When violations are equal, fitness breaks the tie.
                This needs no penalty constant, but scale each constraint so that none dominates the sum.

        The settings (problem-specific; the defaults are common starting points from the literature, not tuned values):
            hms: harmony memory size, the number of harmonies kept.
            hmcr: harmony memory considering rate, the probability of taking each value from memory rather than at
                random.
            par: pitch adjusting rate, the probability of adjusting a value taken from memory.
            mpap: maximum pitch adjustment proportion, the furthest a Continuous value moves, as a proportion of its
                distance to the bound it moves toward.
            mpai: maximum pitch adjustment index, the most positions a Discrete value moves.
            max_imp: maximum improvisations, the number of new harmonies each run generates. Each run makes
                hms + max_imp fitness evaluations.

        Running:
            num_runs: how many independent searches to run. The best harmony across all of them is returned.
            num_processes: how many processes to run them on. None means one per available CPU. It's capped at
                num_runs, and with 1 the runs happen one after another in this process. With more than 1, the runs
                happen in a pool of worker processes, so fitness, violation, and the variables must be picklable (for
                example, functions defined at the top level of a module, not lambdas), and the call must be under
                if __name__ == '__main__': in a script. Under the spawn and forkserver start methods, the worker
                processes must also be able to import the functions, so functions defined in an interactive session
                (such as Jupyter or the REPL) or under if __name__ == '__main__': don't work.
            seed: an int >= 0 that makes the search reproducible. Each run gets its own random number generator: run 0
                is seeded with seed itself and the others with seeds derived from it, so the results don't depend on
                num_processes. None picks a random seed, which is recorded in the Result. The global random module is
                never used.
            initial_harmonies: optionally, exactly hms rows of values to start the memory with, instead of random ones.

        Raises TypeError or ValueError for an invalid argument, before any run starts. During a run, raises TypeError if
        fitness or violation doesn't return a number, ValueError if fitness returns NaN or violation returns a negative
        number or NaN, and whatever fitness or violation raises. With more than one process, the first run to fail
        stops the others, each at its next fitness call, and if a worker process ends unexpectedly (for example, killed
        for using too much memory), raises concurrent.futures.process.BrokenProcessPool.
    """
    if not callable(fitness):
        if hasattr(fitness, 'get_fitness'):
            raise TypeError('fitness must be callable. To migrate a 1.x ObjectiveFunctionInterface, see "Migrating '
                            'from 1.x" in the README (https://github.com/lanl/pyHarmonySearch#migrating-from-1x).')
        raise TypeError('fitness must be callable')
    if violation is not None and not callable(violation):
        raise TypeError('violation must be callable or None')
    variables = _check_variables(variables)
    if not isinstance(maximize, bool):
        raise TypeError(f'maximize must be a bool, not {type(maximize).__name__}')
    hms = _check_int('hms', hms, 1)
    mpai = _check_int('mpai', mpai, 0)
    max_imp = _check_int('max_imp', max_imp, 0)
    num_runs = _check_int('num_runs', num_runs, 1)
    for name, value in (('hmcr', hmcr), ('par', par), ('mpap', mpap)):
        _check_real(name, value)
        if not 0 <= value <= 1:
            raise ValueError(f'{name} must be between 0 and 1, got {value!r}')
    if num_processes is None:
        num_processes = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    else:
        num_processes = _check_int('num_processes', num_processes, 1)
    seed = secrets.randbits(64) if seed is None else _check_int('seed', seed, 0)
    initial_harmonies = _check_initial_harmonies(initial_harmonies, variables, hms)
    settings = _Settings(maximize=maximize, hms=hms, hmcr=hmcr, par=par, mpap=mpap, mpai=mpai, max_imp=max_imp)

    problem = (fitness, violation, variables, settings, initial_harmonies)
    # Every run's seed is fixed here, before any run starts, so the results don't depend on which process does which
    # run. Run 0 uses seed itself, so a single seeded run draws the same numbers as 1.5.0 did after random.seed(seed).
    master = Random(seed)
    run_seeds = [seed, *(master.getrandbits(64) for _ in range(num_runs - 1))]
    num_processes = min(num_processes, num_runs, _MAX_PROCESSES)

    start = perf_counter()
    if num_processes == 1:
        runs = [_run(*problem, run_seed) for run_seed in run_seeds]
    else:
        runs = _run_in_processes(_pickle(problem), run_seeds, num_processes)
    elapsed_time = timedelta(seconds=perf_counter() - start)

    best = _best((run.best for run in runs), maximize)
    return Result(best=best, runs=tuple(runs), seed=seed, elapsed_time=elapsed_time)


def _check_int(name: str, value: Any, minimum: int) -> int:
    # Returns a plain int, since Random() rejects other integer types (such as NumPy's).
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an int, not {type(value).__name__}')
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value!r}')
    return int(value)


def _check_variables(variables: Any) -> tuple[Variable, ...]:
    if not isinstance(variables, Iterable):
        raise TypeError(f'variables must be a sequence of variables, not {type(variables).__name__}')
    variables = tuple(variables)
    if not variables:
        raise ValueError('variables must not be empty')
    for i, variable in enumerate(variables):
        if not isinstance(variable, Continuous | Discrete | Fixed):
            raise TypeError(f'variables[{i}] must be a Continuous, Discrete, or Fixed, not {type(variable).__name__}')
    return variables


def _check_initial_harmonies(initial_harmonies: Any, variables: tuple[Variable, ...],
                             hms: int) -> tuple[tuple, ...] | None:
    """
        Validate initial_harmonies and return them as tuples, with each Discrete value replaced by the variable's own
        value (so, for example, 1.0 becomes 1).
    """
    if initial_harmonies is None:
        return None
    if not isinstance(initial_harmonies, Iterable):
        raise TypeError(f'initial_harmonies must be a sequence of rows, not {type(initial_harmonies).__name__}')
    rows = []
    for r, row in enumerate(initial_harmonies):
        if isinstance(row, str | bytes) or not isinstance(row, Iterable):
            raise TypeError(f'initial_harmonies[{r}] must be a sequence of values, not {type(row).__name__}')
        rows.append(tuple(row))
    if len(rows) != hms:
        raise ValueError(f'initial_harmonies must have hms = {hms} rows, got {len(rows)}')
    checked = []
    for r, row in enumerate(rows):
        if len(row) != len(variables):
            raise ValueError(f'initial_harmonies[{r}] has {len(row)} values, but there are {len(variables)} variables')
        values = []
        for i, (variable, value) in enumerate(zip(variables, row, strict=True)):
            try:
                values.append(variable._check(value))
            except (TypeError, ValueError) as e:
                raise type(e)(f'initial_harmonies[{r}][{i}]: {e}') from None
        checked.append(tuple(values))
    return tuple(checked)


def _pickle(problem: tuple) -> bytes:
    try:
        return pickle.dumps(problem)
    except Exception as e:
        raise TypeError('fitness, violation, and variables must be picklable to run on more than one process: define '
                        'the functions at the top level of a module (not as lambdas or nested functions), or pass '
                        f'num_processes=1 ({e})') from e


def _key(harmony: Harmony, maximize: bool) -> tuple[float, float]:
    # The one place harmonies are compared. Deb's feasibility rules, as a sort key where smaller is better: violation
    # first (0 for every feasible harmony), so feasible beats infeasible and lower violation beats higher, then fitness
    # (negated when maximizing). Unlike adding a penalty to the fitness, this needs no penalty constant to tune. Deb's
    # rules ignore fitness between two infeasible harmonies; here it only breaks ties between equal violations. Without
    # a violation function, every violation is 0 and this compares fitness alone.
    return harmony.violation, (-harmony.fitness if maximize else harmony.fitness)


def _best(harmonies: Iterable[Harmony], maximize: bool) -> Harmony:
    return min(harmonies, key=lambda harmony: _key(harmony, maximize))  # min() keeps the first on ties


class _Memory:

    """
        The harmony memory: hms harmonies, the search's working population. New harmonies are built from its values,
        and a new harmony that beats the worst one replaces it, so the memory improves over time. Each harmony's key and
        the position of the worst harmony are cached, so an improvisation that doesn't get in costs O(1).
    """

    __slots__ = ('harmonies', 'keys', 'maximize', 'worst')

    def __init__(self, harmonies: list[Harmony], maximize: bool) -> None:
        self.harmonies = harmonies
        self.maximize = maximize
        self.keys = [_key(harmony, maximize) for harmony in harmonies]
        self._find_worst()

    def _find_worst(self) -> None:
        self.worst = max(range(len(self.keys)), key=self.keys.__getitem__)  # max() keeps the first on ties

    def add(self, harmony: Harmony) -> None:
        """
            Replace the worst harmony with the given one if it's strictly better and its values aren't already in
            memory. Rejecting duplicates keeps the memory diverse; the original paper doesn't address them.
        """
        key = _key(harmony, self.maximize)
        if key < self.keys[self.worst]:  # the O(1) check first; most new harmonies fail it, skipping the O(hms) scan
            values = harmony.values
            for other in self.harmonies:
                if other.values == values:
                    return
            self.harmonies[self.worst] = harmony
            self.keys[self.worst] = key
            self._find_worst()


def _run(fitness: Callable[[tuple], float], violation: Callable[[tuple], float] | None,
         variables: tuple[Variable, ...], settings: _Settings, initial_harmonies: tuple[tuple, ...] | None,
         seed: int, rng: Random | None = None) -> Run:
    """
        One harmony search, the algorithm of Geem et al. (2001). The analogy is a band improvising: each musician
        (variable) plays a note (value), and the band remembers its best harmonies (solutions).

        1. Fill the harmony memory with hms harmonies: random ones, or initial_harmonies.
        2. Improvise a new harmony, one value per variable. With probability hmcr, take the value from a random harmony
           in memory (memory consideration), and then, with probability par, nudge it (pitch adjustment; mpap and
           mpai limit how far, see the variables). Otherwise, draw a random value (random selection). So hmcr trades
           exploiting the memory against exploring, and par is a local search around what's remembered.
        3. If the new harmony is better than the worst in memory, it replaces it (see _Memory.add()).
        4. Repeat steps 2 and 3 max_imp times, and return the best harmony in memory.

        rng is only given by tests; otherwise it's seeded with seed. The random draws (hmcr, then the memory position,
        then par, then the variable's own draws) are in the same order as 1.5.0, so seeded runs reproduce it exactly.
    """
    if rng is None:
        rng = Random(seed)

    def evaluate(values: tuple) -> Harmony:
        # Calls fitness, then violation, on the same tuple (documented, so users can cache work they share), and checks
        # what they return, so a bad value fails here rather than as a confusing comparison error later.
        f = fitness(values)
        try:
            nan = math.isnan(f)
        except TypeError:
            raise TypeError(f'fitness must return a number, got {f!r} for {values!r}') from None
        except OverflowError:  # an int too large for a float, which still compares correctly
            nan = False
        except (ArithmeticError, ValueError) as e:  # such as Decimal('sNaN'), which can't be converted to a float
            raise ValueError(f"fitness returned {f!r} for {values!r}, which isn't a valid number ({e})") from None
        if nan:
            raise ValueError(f'fitness returned NaN for {values!r}')
        if violation is None:
            return Harmony(values, f)
        v = violation(values)
        try:
            valid = v >= 0
        except TypeError:
            raise TypeError(f'violation must return a number, got {v!r} for {values!r}') from None
        except ArithmeticError:  # a NaN that can't be compared, such as Decimal('NaN')
            valid = False
        if not valid:
            raise ValueError(f'violation must return a number >= 0, got {v!r} for {values!r}')
        return Harmony(values, f, v)

    hms, hmcr, par = settings.hms, settings.hmcr, settings.par
    if initial_harmonies is None:
        initial_harmonies = [tuple(variable._sample(rng) for variable in variables) for _ in range(hms)]
    # The initial memory isn't deduplicated: when hms exceeds the number of possible harmonies, that would never end.
    memory = _Memory([evaluate(values) for values in initial_harmonies], settings.maximize)
    harmonies = memory.harmonies  # updated in place
    history = [tuple(harmonies)]

    indexed_variables = tuple(enumerate(variables))
    for num_imp in range(1, settings.max_imp + 1):
        values = []
        for i, variable in indexed_variables:
            if isinstance(variable, Fixed):
                values.append(variable.value)  # no random draws, so a Fixed variable doesn't shift the others' draws
            elif rng.random() < hmcr:
                # memory consideration: the value this variable has in a random harmony from memory
                value = harmonies[rng.randrange(hms)].values[i]
                # pitch adjustment: sometimes move that value a little
                values.append(variable._adjust(value, rng, settings) if rng.random() < par else value)
            else:
                values.append(variable._sample(rng))  # random selection
        memory.add(evaluate(tuple(values)))
        if num_imp % hms == 0:
            history.append(tuple(harmonies))  # a snapshot; the Harmony objects are immutable, so sharing them is safe

    return Run(best=_best(harmonies, settings.maximize), memory=tuple(harmonies), history=tuple(history), seed=seed)


def _run_in_processes(problem: bytes, run_seeds: list[int], num_processes: int) -> list[Run]:
    """
        Do one run per seed of the pickled problem on a pool of num_processes worker processes, and return the runs in
        order. The first run to fail, or a Ctrl+C, stops the others, and its exception is raised here.

        This uses concurrent.futures.ProcessPoolExecutor rather than multiprocessing.Pool. When a worker process dies
        (for example, killed by the operating system for using too much memory), Pool waits forever for the run it
        lost, while the executor notices and raises BrokenProcessPool.

        Stopping the other runs takes care. Killing the workers, as Pool.terminate() and the executor's
        terminate_workers() (Python 3.14+) do, can kill one while it holds a lock on a queue the workers share, or
        while it's halfway through sending a result. The rest of the pool then waits forever for the lock or the rest
        of the result. So instead, the parent sets a stop flag shared with the workers, which check it before each
        fitness call and end their runs (see _worker()), and cancels the runs that haven't been handed to a worker.
        Cancelling alone isn't enough: the executor hands a few runs ahead to the workers' queue, and those still
        start, then stop at their first fitness call. For the same reason, Ctrl+C interrupts a worker only in the
        middle of a run, never while it's using the queues (see _interrupt_run()).
    """
    stop_flag = multiprocessing.RawValue('b', 0)  # shared memory; it needs no lock, since only the parent writes it
    runs = [None] * len(run_seeds)
    with ProcessPoolExecutor(num_processes, initializer=_init_worker, initargs=(stop_flag,)) as executor:
        try:
            try:
                futures = {executor.submit(_worker, problem, seed): i for i, seed in enumerate(run_seeds)}
            except BrokenProcessPool as e:  # a worker process died before every run was submitted
                raise BrokenProcessPool(_BROKEN_POOL) from e
            for future in as_completed(futures):  # in the order the runs finish
                try:
                    run = future.result()
                except _RunError as e:
                    raise e.original() from e.__cause__  # the cause is the worker's traceback
                except BrokenProcessPool as e:
                    raise BrokenProcessPool(_BROKEN_POOL) from e
                try:
                    runs[futures[future]] = pickle.loads(run)
                except Exception as e:
                    raise TypeError('the result of a run could not be unpickled; fitness and violation must return '
                                    f'numbers that can be pickled and unpickled, or pass num_processes=1 ({e})') from e
        except BaseException:  # a failed run, a dead worker, or a KeyboardInterrupt in this process
            # The flag is set first: if a second Ctrl+C interrupts this handler, leaving the with block still waits
            # for every queued run, but each one stops at its first fitness call.
            stop_flag.value = 1
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        # Leaving the with block waits for the workers to exit. After an exception, that's once each running run has
        # reached its next fitness call and seen the stop flag.
    return runs


_BROKEN_POOL = ('a worker process ended unexpectedly, so the search was stopped. For example, the operating system may '
                'have killed it for using too much memory, or fitness or violation may have crashed it or called '
                "os._exit(). Under the spawn and forkserver start methods, this also happens when the workers can't "
                'start, for example when the script was piped to python on stdin.')

# Whether this worker process is in the middle of a run; see _interrupt_run().
_in_run = False


def _init_worker(stop_flag: Any) -> None:
    """
        Set up a worker process: keep the parent's stop flag, and handle Ctrl+C with _interrupt_run(). If SIGINT is
        ignored (as it is for a background job started from a script), it stays ignored, like in the parent.
    """
    global _stop_flag
    _stop_flag = stop_flag
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
        signal.signal(signal.SIGINT, _interrupt_run)


def _interrupt_run(signum: int, frame: Any) -> None:
    """
        The worker processes' SIGINT handler. Ctrl+C in a terminal reaches every worker as well as the parent.

        A worker in the middle of a run is interrupted as usual, so even a slow fitness call stops at once. The worker
        sends the KeyboardInterrupt back as the run's exception, like any other. At any other time, the signal is
        ignored: the worker is starting up, waiting for a task, loading the problem, pickling a result, or sending it
        back, and interrupting it while it uses the queues could leave a queue's lock held or a result half sent. The
        parent gets its own KeyboardInterrupt and stops the search.
    """
    global _in_run
    if _in_run:
        _in_run = False  # so at most one KeyboardInterrupt is raised, even if it arrives just as the run ends
        raise KeyboardInterrupt


class _Stopped(Exception):

    """
        Ends a run early, because the parent set the stop flag.
    """


def _worker(problem: bytes, seed: int) -> bytes:
    """
        In a worker process, do one run of the pickled problem and return the pickled Run.

        Whatever comes back from here must be something the parent can unpickle: the executor treats a result or
        exception it can't unpickle as a broken pool, which would hide the real error. So the Run is pickled here and
        unpickled by the parent, which reports a failure clearly. Every exception from loading the problem or doing
        the run, KeyboardInterrupt and SystemExit included, is sent back inside a _RunError, which can always be
        unpickled. The one exception raised outside it, for a Run that can't be pickled, is a TypeError with a string
        message, which can be too.
    """
    global _in_run
    try:
        try:
            fitness, *rest = pickle.loads(problem)
        except Exception as e:
            raise TypeError('a worker process could not load the problem (fitness, violation, variables, or '
                            f'initial_harmonies) ({e!r}). Under the spawn and forkserver start methods, workers import '
                            'functions by name, so define them at the top level of a module, not in an interactive '
                            "session (such as Jupyter or the REPL) or under if __name__ == '__main__':, or pass "
                            'num_processes=1.') from None

        def checked_fitness(values: tuple) -> float:
            # Checking the flag here, rather than in _run(), leaves the search and its random draws untouched. It's
            # one read of shared memory per fitness call (about 0.05 microseconds).
            if _stop_flag.value:
                raise _Stopped
            return fitness(values)

        # Ctrl+C can interrupt the worker only while _in_run is True (see _interrupt_run()), and every
        # KeyboardInterrupt is caught below, even one raised just as the finally clause starts.
        _in_run = True
        try:
            run = _run(checked_fitness, *rest, seed)
        finally:
            _in_run = False
    except BaseException as e:
        try:
            error = pickle.dumps(e)
        except Exception:
            error = None
        # The exception's last traceback line, plus any notes added to it (which follow it, on 3.11+).
        raise _RunError(error, ''.join(traceback.format_exception_only(e)).strip()) from e
    try:
        return pickle.dumps(run)
    except Exception as e:
        raise TypeError(f'the result of a run could not be pickled to send it back from its worker process; fitness '
                        f'and violation must return picklable numbers, or pass num_processes=1 ({e})') from e


class _RunError(Exception):

    """
        Carries the exception that ended a run from its worker process: the pickled exception (or None if it can't be
        pickled) and its description. Unlike some exceptions, this can always be unpickled.
    """

    def original(self) -> BaseException:
        error, description = self.args
        try:
            return pickle.loads(error)
        except Exception:  # including None, or an exception class that only exists in the worker
            return RuntimeError(description)

    def __str__(self) -> str:
        return self.args[1]
