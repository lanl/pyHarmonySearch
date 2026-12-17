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

# Tests of harmony_search(): argument validation, seeding, combining runs, multiprocessing, and the package's exports.

import contextlib
import importlib
import multiprocessing
import os
import pickle
import random
import signal
import subprocess
import sys
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import timedelta
from pathlib import Path

import helpers
import pytest
from helpers import (
    NeedsTwoArguments,
    excess,
    exit_3,
    nan,
    raise_local_exception,
    raise_needs_two_arguments,
    stop_flag_value,
    total,
    unloadable,
    unpicklable,
)

import pyharmonysearch
from pyharmonysearch import Continuous, Discrete, Fixed, Harmony, Result, Run, harmony_search

search = importlib.import_module('pyharmonysearch.search')

VARIABLES = [Continuous(0, 10), Discrete(range(5))]
SMALL = {'hms': 3, 'max_imp': 20}


@pytest.fixture(autouse=True)
def stop_flag(monkeypatch):
    """
        Give this process a fresh stop flag, as _init_worker() gives a worker process, so the _worker() tests can
        call _worker() here. Restores the module's _stop_flag (None) after every test.
    """
    monkeypatch.setattr(search, '_stop_flag', multiprocessing.RawValue('b', 0))
    return search._stop_flag


# Validation

@pytest.mark.parametrize(('arguments', 'error', 'message'), [
    ({'fitness': 1}, TypeError, 'fitness must be callable'),
    ({'violation': 1}, TypeError, 'violation must be callable'),
    ({'variables': Continuous(0, 1)}, TypeError, 'variables must be a sequence'),
    ({'variables': []}, ValueError, 'variables must not be empty'),
    ({'variables': [Continuous(0, 1), (0, 1)]}, TypeError, r'variables\[1\] must be'),
    ({'maximize': 1}, TypeError, 'maximize must be a bool'),
    ({'hms': 0}, ValueError, 'hms must be >= 1'),
    ({'hms': 2.0}, TypeError, 'hms must be an int'),
    ({'hms': True}, TypeError, 'hms must be an int'),
    ({'mpai': -1}, ValueError, 'mpai must be >= 0'),
    ({'max_imp': -1}, ValueError, 'max_imp must be >= 0'),
    ({'num_runs': 0}, ValueError, 'num_runs must be >= 1'),
    ({'num_processes': 0}, ValueError, 'num_processes must be >= 1'),
    ({'num_processes': 1.5}, TypeError, 'num_processes must be an int'),
    ({'seed': 1.5}, TypeError, 'seed must be an int'),
    ({'seed': '1'}, TypeError, 'seed must be an int'),
    ({'seed': -1}, ValueError, 'seed must be >= 0'),
    ({'hmcr': 1.1}, ValueError, 'hmcr must be between 0 and 1'),
    ({'par': -0.1}, ValueError, 'par must be between 0 and 1'),
    ({'mpap': float('nan')}, ValueError, 'mpap must be between 0 and 1'),
    ({'hmcr': '0.5'}, TypeError, 'hmcr must be a real number'),
    ({'initial_harmonies': 5}, TypeError, 'initial_harmonies must be a sequence of rows'),
    ({'initial_harmonies': [[1, 1], 'ab', [1, 1]]}, TypeError, r'initial_harmonies\[1\] must be a sequence of values'),
    ({'initial_harmonies': [[1, 1], [1, 1], 1]}, TypeError, r'initial_harmonies\[2\] must be a sequence of values'),
    ({'initial_harmonies': [[1, 1]] * 2}, ValueError, 'must have hms = 3 rows, got 2'),
    ({'initial_harmonies': [[1, 1]] * 2 + [[1]]}, ValueError, r'initial_harmonies\[2\] has 1 values'),
    ({'initial_harmonies': [[1, 1]] * 2 + [[11, 1]]}, ValueError, r'initial_harmonies\[2\]\[0\]: 11 is outside'),
    ({'initial_harmonies': [[1, 1]] * 2 + [[1, 5]]}, ValueError, r'initial_harmonies\[2\]\[1\]: 5 is not one of'),
    ({'initial_harmonies': [[1, 1]] * 2 + [['1', 1]]}, TypeError, r'initial_harmonies\[2\]\[0\]: a Continuous value'),
])
def test_invalid_arguments_raise_before_any_run(arguments, error, message):
    calls = []
    arguments = {'fitness': lambda values: calls.append(values) or 0, 'variables': VARIABLES, **SMALL, **arguments}

    with pytest.raises(error, match=message):
        harmony_search(**arguments)

    assert calls == []


def test_a_1x_objective_function_gets_a_migration_hint():
    class ObjectiveFunction:
        def get_fitness(self, vector):
            return 0

    with pytest.raises(TypeError, match=r'fitness must be callable\. To migrate a 1\.x'):
        harmony_search(ObjectiveFunction(), VARIABLES)


def test_boundary_arguments_are_valid():
    result = harmony_search(total, VARIABLES, hms=1, hmcr=0, par=1, mpap=0, mpai=0, max_imp=0, num_processes=1)

    assert len(result.runs[0].memory) == 1


def test_integer_arguments_become_plain_ints():
    class Int(int):  # stands in for other integer types, such as NumPy's, which random.Random() rejects as seeds
        pass

    result = harmony_search(total, VARIABLES, hms=Int(3), max_imp=Int(3), seed=Int(5), num_processes=Int(1))

    assert type(result.seed) is int
    assert result == harmony_search(total, VARIABLES, hms=3, max_imp=3, seed=5)


def test_initial_harmonies_are_used_and_normalized():
    initial = [[1, 1.0], (2, 2), [3, 3]]  # any iterable rows; 1.0 is stored as the Discrete value 1
    variables = [Continuous(0, 10), Discrete((1, 2, 3))]

    result = harmony_search(total, variables, hms=3, max_imp=0, initial_harmonies=iter(initial))

    assert [harmony.values for harmony in result.runs[0].memory] == [(1, 1), (2, 2), (3, 3)]
    assert type(result.runs[0].memory[0].values[1]) is int


def test_variables_can_be_any_iterable():
    result = harmony_search(total, (variable for variable in VARIABLES), **SMALL)

    assert len(result.best.values) == 2


# Results

def test_result_fields():
    result = harmony_search(total, VARIABLES, violation=excess, num_runs=3, seed=4, num_processes=1, **SMALL)

    assert isinstance(result, Result)
    assert isinstance(result.elapsed_time, timedelta)
    assert result.seed == 4
    assert len(result.runs) == 3
    for run in result.runs:
        assert isinstance(run, Run)
        assert all(isinstance(harmony, Harmony) for harmony in run.memory)
        assert run.best in run.memory
        assert len(run.history) == 1 + SMALL['max_imp'] // SMALL['hms']


@pytest.mark.parametrize(('maximize', 'expected'), [(True, 1), (False, 2)])
def test_best_across_runs(monkeypatch, maximize, expected):
    bests = iter([Harmony((5,), 5), Harmony((7,), 7), Harmony((3,), 3)])
    monkeypatch.setattr(search, '_run', lambda *task: Run(next(bests), (), (), task[-1]))

    result = harmony_search(total, VARIABLES, maximize=maximize, num_runs=3, num_processes=1)

    assert result.best is result.runs[expected].best


def test_best_across_runs_keeps_the_first_on_ties(monkeypatch):
    monkeypatch.setattr(search, '_run', lambda *task: Run(Harmony((task[-1],), 5), (), (), task[-1]))

    result = harmony_search(total, VARIABLES, num_runs=3, num_processes=1)

    assert result.best is result.runs[0].best


def test_harmony_feasible():
    assert Harmony((1,), 5).feasible
    assert Harmony((1,), 5, 0.0).feasible
    assert not Harmony((1,), 5, 0.1).feasible


def test_results_are_immutable():
    result = harmony_search(total, VARIABLES, **SMALL)

    with pytest.raises(AttributeError):
        result.best = None
    with pytest.raises(AttributeError):
        result.runs[0].seed = 1


# Seeding

def test_same_seed_gives_the_same_result():
    assert harmony_search(total, VARIABLES, seed=7, **SMALL) == harmony_search(total, VARIABLES, seed=7, **SMALL)
    assert harmony_search(total, VARIABLES, seed=7, **SMALL) != harmony_search(total, VARIABLES, seed=8, **SMALL)


def test_runs_in_one_search_differ():
    result = harmony_search(total, VARIABLES, seed=7, num_runs=3, num_processes=1, **SMALL)

    # Run 0 uses the seed itself, and the later runs use 64-bit seeds drawn from a generator seeded with it.
    master = random.Random(7)
    assert [run.seed for run in result.runs] == [7, master.getrandbits(64), master.getrandbits(64)]
    assert len({run.memory for run in result.runs}) == 3


def test_a_run_can_be_repeated_from_its_seed():
    result = harmony_search(total, VARIABLES, seed=7, num_runs=3, num_processes=1, **SMALL)

    for run in result.runs:
        assert harmony_search(total, VARIABLES, seed=run.seed, **SMALL).runs == (run,)


def test_run_0_matches_a_random_generator_with_the_same_seed():
    # Seed s gives the same first run as random.Random(s), which is how 1.x runs can be reproduced.
    run = search._run(total, None, tuple(VARIABLES), search._Settings(False, 3, 0.9, 0.3, 0.1, 1, 20), None, 0,
                      random.Random(7))

    assert harmony_search(total, VARIABLES, seed=7, hmcr=0.9, par=0.3, mpap=0.1, mpai=1, **SMALL).runs[0] == \
        Run(run.best, run.memory, run.history, 7)


def test_seeded_run_reproduces_1_5_0():
    # Golden values from 1.5.0's 2-D_discrete_x.py example with hms 10 and max_imp 500, after random.seed(2026).
    def fitness(values):
        x, y = values
        return -(x ** 2 + (y + 1) ** 2) + 4

    result = harmony_search(fitness, [Discrete(range(-100, 101)), Continuous(-1000, 1000)], maximize=True, hms=10,
                            hmcr=0.75, par=0.5, mpap=0.25, mpai=10, max_imp=500, seed=2026)

    assert result.best == Harmony((0, -4.860640335348876), -10.904543798922681)


def test_without_a_seed_one_is_generated_and_recorded():
    first = harmony_search(total, VARIABLES, **SMALL)
    second = harmony_search(total, VARIABLES, **SMALL)

    assert first.seed != second.seed
    assert harmony_search(total, VARIABLES, seed=first.seed, **SMALL) == first


def test_global_random_state_is_untouched():
    state = random.getstate()

    harmony_search(total, VARIABLES, seed=1, num_runs=2, num_processes=1, **SMALL)

    assert random.getstate() == state


# Processes

class FakeExecutor:

    """
        Stands in for ProcessPoolExecutor, so the multiprocess path is covered and deterministic. Each run happens in
        this process, when harmony_search() waits for its result (see the fake_executor fixture). Runs happen last
        first, so results arrive out of order, and a failure leaves the remaining runs unrun.
    """

    def __init__(self, max_workers, initializer, initargs):
        self.max_workers = max_workers
        self.initializer = initializer
        self.initargs = initargs
        self.events = []
        self.tasks = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.events.append('exit')

    def submit(self, fn, *args):
        future = Future()
        self.tasks.append((future, fn, args))
        return future

    def shutdown(self, wait, cancel_futures):
        self.events.append(('shutdown', wait, cancel_futures))

    def as_completed(self, futures):
        for future, fn, args in reversed(self.tasks):
            self.events.append('run')
            try:
                future.set_result(fn(*args))
            except BaseException as e:
                future.set_exception(e)
            yield future


@pytest.fixture
def fake_executor(monkeypatch):
    """Patch ProcessPoolExecutor with FakeExecutor and return the list of executors created."""
    executors = []

    def factory(*args, **kwargs):
        executors.append(FakeExecutor(*args, **kwargs))
        # Do what _init_worker() does in a worker process, except set a SIGINT handler, which would change this one's.
        monkeypatch.setattr(search, '_stop_flag', executors[-1].initargs[0])
        return executors[-1]

    monkeypatch.setattr(search, 'ProcessPoolExecutor', factory)
    monkeypatch.setattr(search, 'as_completed', lambda futures: executors[-1].as_completed(futures))
    return executors


@pytest.mark.parametrize(('num_processes', 'num_runs', 'expected'), [(None, 2, 2), (4, 3, 3), (2, 5, 2)])
def test_pool_size(fake_executor, monkeypatch, num_processes, num_runs, expected):
    monkeypatch.setattr(search.os, 'process_cpu_count', lambda: 8, raising=False)

    harmony_search(total, VARIABLES, num_runs=num_runs, num_processes=num_processes, **SMALL)

    assert fake_executor[0].max_workers == expected
    assert fake_executor[0].events == ['run'] * num_runs + ['exit']
    assert fake_executor[0].initializer is search._init_worker
    assert fake_executor[0].initargs[0].value == 0  # the stop flag


def test_pool_size_is_capped(fake_executor, monkeypatch):
    # ProcessPoolExecutor allows at most 61 workers on Windows.
    monkeypatch.setattr(search, '_MAX_PROCESSES', 3)

    harmony_search(total, VARIABLES, num_runs=5, num_processes=4, **SMALL)

    assert fake_executor[0].max_workers == 3


@pytest.mark.parametrize(('num_processes', 'num_runs', 'cpus'), [(None, 1, 8), (None, 5, None), (1, 5, 8)])
def test_one_process_runs_without_a_pool(fake_executor, monkeypatch, num_processes, num_runs, cpus):
    # os.cpu_count() can return None, and process_cpu_count() only exists on 3.13+
    monkeypatch.setattr(search.os, 'process_cpu_count', lambda: cpus, raising=False)

    result = harmony_search(lambda values: 0, VARIABLES, num_runs=num_runs, num_processes=num_processes, **SMALL)

    assert fake_executor == []
    assert len(result.runs) == num_runs


def test_cpu_count_is_used_without_process_cpu_count(fake_executor, monkeypatch):
    monkeypatch.delattr(search.os, 'process_cpu_count', raising=False)
    monkeypatch.setattr(search.os, 'cpu_count', lambda: 3)

    harmony_search(total, VARIABLES, num_runs=5, **SMALL)

    assert fake_executor[0].max_workers == 3


def test_pool_and_serial_give_the_same_result(fake_executor):
    serial = harmony_search(total, VARIABLES, seed=3, num_runs=3, num_processes=1, **SMALL)

    assert harmony_search(total, VARIABLES, seed=3, num_runs=3, num_processes=2, **SMALL) == serial
    assert len(fake_executor) == 1


@pytest.mark.parametrize(('arguments', 'unpicklable'), [
    ({'fitness': lambda values: 0}, 'lambda'),
    ({'violation': lambda values: 0}, 'lambda'),
    ({'variables': [Fixed(x for x in ())]}, 'generator'),
])
def test_unpicklable_arguments_raise_before_a_pool_starts(fake_executor, arguments, unpicklable):
    arguments = {'fitness': total, 'variables': VARIABLES, **arguments}

    with pytest.raises(TypeError, match=f'must be picklable.*num_processes=1.*{unpicklable}'):
        harmony_search(**arguments, num_runs=2, num_processes=2)

    assert fake_executor == []


def raise_in(target, error):
    """Return a stand-in for the function named target, raising error."""
    def stand_in(*args):
        raise error

    return target, stand_in


@pytest.mark.parametrize(('target', 'error', 'raised'), [
    ('_run', ValueError('fitness returned NaN'), ValueError),  # a failed run, sent back by its worker
    ('_run', KeyboardInterrupt, KeyboardInterrupt),  # a run interrupted by Ctrl+C, sent back by its worker
    ('_worker', KeyboardInterrupt, KeyboardInterrupt),  # Ctrl+C in the parent process, while it waits for results
    ('_worker', BrokenProcessPool('terminated abruptly'), BrokenProcessPool),  # a worker process that died
])
def test_the_first_failure_stops_the_search(fake_executor, monkeypatch, target, error, raised):
    monkeypatch.setattr(search, *raise_in(target, error))

    with pytest.raises(raised):
        harmony_search(total, VARIABLES, num_runs=3, num_processes=2, **SMALL)

    assert fake_executor[0].events == ['run', ('shutdown', False, True), 'exit']
    assert fake_executor[0].initargs[0].value == 1  # tells the running runs to stop


@pytest.mark.parametrize('when', ['submit', 'result'])
def test_a_dead_worker_is_explained(fake_executor, monkeypatch, when):
    error = BrokenProcessPool('terminated abruptly')
    if when == 'submit':  # a worker died before every run was submitted
        monkeypatch.setattr(FakeExecutor, 'submit', raise_in('submit', error)[1])
    else:
        monkeypatch.setattr(search, *raise_in('_worker', error))

    with pytest.raises(BrokenProcessPool, match=r'worker process ended unexpectedly.*too much memory') as info:
        harmony_search(total, VARIABLES, num_runs=2, num_processes=2, **SMALL)

    assert info.value.__cause__ is error
    assert fake_executor[0].initargs[0].value == 1


def test_pool_reports_a_result_it_cannot_unpickle(fake_executor):
    with pytest.raises(TypeError, match=r'result of a run could not be unpickled.*refusing to unpickle'):
        harmony_search(unloadable, VARIABLES, num_runs=2, num_processes=2, **SMALL)


def test_each_pool_gets_a_new_stop_flag(fake_executor):
    # Regression test: a Ctrl+C in an earlier search (e.g. in a REPL) mustn't stop later searches.
    with pytest.raises(ValueError, match='fitness returned NaN'):
        harmony_search(nan, VARIABLES, num_runs=2, num_processes=2, **SMALL)

    result = harmony_search(total, VARIABLES, num_runs=2, num_processes=2, **SMALL)

    assert fake_executor[1].initargs[0].value == 0
    assert all(isinstance(run, Run) for run in result.runs)


@pytest.mark.parametrize('start_method', ['fork', 'forkserver', 'spawn'])
def test_workers_share_the_stop_flag(start_method):
    # spawn and forkserver workers re-import the module, so the flag must reach them through _init_worker().
    stop_flag = multiprocessing.RawValue('b', 0)
    context = multiprocessing.get_context(start_method)

    with ProcessPoolExecutor(1, mp_context=context, initializer=search._init_worker, initargs=(stop_flag,)) as executor:
        before = executor.submit(stop_flag_value).result()
        stop_flag.value = 1
        after = executor.submit(stop_flag_value).result()

    assert (before, after) == (0, 1)


def test_harmony_search_with_real_pool():
    # Exercises pickling the problem and the results across processes (on Linux: fork, or forkserver on Python 3.14+).
    pooled = harmony_search(total, VARIABLES, violation=excess, seed=2, num_runs=3, num_processes=2, **SMALL)

    assert pooled == harmony_search(total, VARIABLES, violation=excess, seed=2, num_runs=3, num_processes=1, **SMALL)
    # pickling a whole Run keeps its history sharing harmonies with its memory
    assert all(a is b for a, b in zip(pooled.runs[0].history[-1], pooled.runs[0].memory, strict=True))


def test_real_pool_reports_a_failed_run():
    with pytest.raises(ValueError, match='fitness returned NaN') as info:
        harmony_search(nan, VARIABLES, num_runs=2, num_processes=2, **SMALL)

    # It's raised from the worker's traceback, so the user sees where in the run it happened.
    assert ', in evaluate\n' in str(info.value.__cause__)


# The tests below run their searches in a separate Python process, so a regression fails the test instead of hanging
# the test suite.

def start_python(code, **kwargs):
    # In a new session, so finish() can kill the search's worker processes too.
    return subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, cwd=Path(__file__).parent.parent, **kwargs)


def finish(process, timeout=60):
    """Return the process's output, or fail if it hasn't exited after timeout seconds."""
    try:
        return process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f'still running after {timeout} s')
    finally:
        with contextlib.suppress(ProcessLookupError):  # nothing left to kill
            os.killpg(process.pid, signal.SIGKILL)


@pytest.mark.parametrize(('fitness', 'message'), [
    ('raise_needs_two_arguments', 'RuntimeError: helpers.NeedsTwoArguments: bad'),
    ('raise_local_exception', 'RuntimeError: helpers.raise_local_exception.<locals>.Local: bad fitness'),
    ('exit_3', 'SystemExit: 3'),
    ('unloadable', 'TypeError: the result of a run could not be unpickled'),
    ('unpicklable', 'TypeError: the result of a run could not be pickled'),
    ('exit_process', 'BrokenProcessPool: a worker process ended unexpectedly'),
])
def test_real_pool_reports_errors_instead_of_hanging(fitness, message):
    # Regression test: with multiprocessing.Pool, each of these made the search wait forever.
    out, err = finish(start_python(f"""
import sys
sys.path.insert(0, 'tests')
from helpers import {fitness}
from pyharmonysearch import Continuous, harmony_search

try:
    harmony_search({fitness}, [Continuous(0, 1)], hms=2, max_imp=2, num_runs=2, num_processes=2)
except BaseException as e:
    print(f'{{type(e).__name__}}: {{e}}')
"""))

    assert out.startswith(message), err


@pytest.mark.parametrize('start_method', ['spawn', 'forkserver'])
def test_interactive_functions_raise_instead_of_hanging(start_method):
    # Regression test: workers can't import a function defined in a session with no file (here, python -c), and the
    # lost run used to make the pool wait forever. Importing pyharmonysearch also used to fix the start method.
    out, err = finish(start_python(f"""
import multiprocessing
from pyharmonysearch import Continuous, harmony_search
multiprocessing.set_start_method({start_method!r})

def fitness(values):
    return values[0]

try:
    harmony_search(fitness, [Continuous(0, 1)], hms=2, max_imp=2, num_runs=2, num_processes=2)
except TypeError as e:
    print(e)
"""))

    assert 'could not load the problem (fitness, violation' in out, err


def test_the_first_failed_run_stops_the_others(tmp_path):
    # One run fails at once. The other would take hours, unless it sees the stop flag.
    out, err = finish(start_python("""
import sys
sys.path.insert(0, 'tests')
from helpers import fail_in_one_run
from pyharmonysearch import Continuous, harmony_search

try:
    harmony_search(fail_in_one_run, [Continuous(0, 1)], max_imp=10**9, num_runs=2, num_processes=2)
except ValueError as e:
    print(e)
""", env={**os.environ, 'FAIL_ONCE_FILE': str(tmp_path / 'failed')}))

    assert 'fitness returned NaN' in out, err


@pytest.mark.parametrize('start_method', ['fork', 'forkserver', 'spawn'])
def test_ctrl_c_stops_the_search(start_method):
    # Ctrl+C in a terminal sends SIGINT to the whole process group. Both workers are in minute-long fitness calls, so
    # the search only stops promptly if Ctrl+C interrupts them.
    process = start_python(f"""
import multiprocessing
import sys
sys.path.insert(0, 'tests')
from helpers import announce_and_sleep
from pyharmonysearch import Continuous, harmony_search
multiprocessing.set_start_method({start_method!r})

try:
    harmony_search(announce_and_sleep, [Continuous(0, 1)], hms=2, max_imp=2, num_runs=2, num_processes=2)
except KeyboardInterrupt:
    print('KeyboardInterrupt')
""")
    try:
        # Wait, with a deadline, until both runs are in fitness.
        lines = []
        reader = threading.Thread(target=lambda: lines.extend([process.stdout.readline(), process.stdout.readline()]),
                                  daemon=True)
        reader.start()
        reader.join(timeout=30)
        assert lines == ['in fitness\n'] * 2, 'the runs did not start'
        os.killpg(process.pid, signal.SIGINT)
    finally:
        out, err = finish(process, timeout=30)

    assert out == 'KeyboardInterrupt\n', err
    assert process.returncode == 0


# _worker()

PROBLEM = (total, None, (Continuous(0, 1),), search._Settings(False, 2, 0.9, 0.3, 0.1, 1, 4), None)
TASK = (pickle.dumps(PROBLEM), 0)


def task(fitness):
    return pickle.dumps((fitness, *PROBLEM[1:])), 0


def worker_error(worker_task):
    """Run _worker() on the task, and return the exception it sends back to the parent."""
    with pytest.raises(search._RunError) as info:
        search._worker(*worker_task)
    return info.value.original()


@pytest.mark.parametrize(('current', 'installed'), [(signal.default_int_handler, True), (signal.SIG_IGN, False)])
def test_init_worker(monkeypatch, current, installed):
    handlers = []
    monkeypatch.setattr(search.signal, 'getsignal', lambda signum: current)
    monkeypatch.setattr(search.signal, 'signal', lambda *handler: handlers.append(handler))
    stop_flag = multiprocessing.RawValue('b', 0)

    search._init_worker(stop_flag)

    assert search._stop_flag is stop_flag
    # An ignored SIGINT (e.g. in a background job) stays ignored.
    assert handlers == ([(signal.SIGINT, search._interrupt_run)] if installed else [])


def test_worker_runs_search():
    run = search._worker(*TASK)

    assert pickle.loads(run) == search._run(*PROBLEM, 0)


def test_worker_stops_once_the_flag_is_set(stop_flag):
    stop_flag.value = 1

    assert isinstance(worker_error(TASK), search._Stopped)


def test_worker_can_be_interrupted_only_during_a_run(monkeypatch):
    def run(*args):
        assert search._in_run
        search._interrupt_run(signal.SIGINT, None)  # as if Ctrl+C were pressed

    monkeypatch.setattr(search, '_run', run)

    assert isinstance(worker_error(TASK), KeyboardInterrupt)
    assert not search._in_run
    search._interrupt_run(signal.SIGINT, None)  # ignored


def test_worker_errors_describe_the_original():
    assert str(search._RunError(None, 'ValueError: bad')) == 'ValueError: bad'


def test_worker_error_descriptions_keep_notes(monkeypatch):
    # Regression test: the description used to be the last line, which is the last note when there are notes.
    def run(*args):
        error = NeedsTwoArguments('bad', 'fitness')  # can't be unpickled, so the parent gets the description
        error.add_note('a note')
        raise error

    monkeypatch.setattr(search, '_run', run)

    assert str(worker_error(TASK)) == 'helpers.NeedsTwoArguments: bad\na note'


@pytest.mark.parametrize(('fitness', 'expected'), [
    (raise_needs_two_arguments, 'helpers.NeedsTwoArguments: bad'),  # can be pickled but not unpickled
    (raise_local_exception, 'Local: bad fitness'),  # can't be pickled
])
def test_worker_replaces_an_exception_that_cannot_be_sent_back(fitness, expected):
    error = worker_error(task(fitness))

    assert type(error) is RuntimeError
    assert str(error).endswith(expected)


def test_worker_sends_back_system_exit():
    error = worker_error(task(exit_3))

    assert isinstance(error, SystemExit)
    assert error.code == 3


def test_worker_reports_a_result_it_cannot_pickle():
    with pytest.raises(TypeError, match=r'result of a run could not be pickled.*refusing to pickle'):
        search._worker(*task(unpicklable))


def test_worker_reports_a_problem_it_cannot_load(monkeypatch):
    monkeypatch.delattr(helpers, 'total')  # as if the worker couldn't import the function

    with pytest.raises(TypeError, match=r'could not load the problem \(fitness, violation.*num_processes=1'):
        raise worker_error(TASK)


# Public API

def test_package_exports():
    assert set(pyharmonysearch.__all__) == {'Continuous', 'Discrete', 'Fixed', 'Harmony', 'Result', 'Run',
                                            'harmony_search'}
    assert pyharmonysearch.harmony_search is search.harmony_search


@pytest.mark.parametrize('name', ['ObjectiveFunctionInterface', 'HarmonySearch', 'harmony_search_serial',
                                  'HarmonySearchResults'])
def test_removed_names_explain_how_to_migrate(name):
    with pytest.raises(ImportError, match=f'{name} was removed in pyHarmonySearch 2.0.*Migrating from 1.x'):
        exec(f'from pyharmonysearch import {name}')


def test_unknown_names_raise_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        pyharmonysearch.nope  # noqa: B018
