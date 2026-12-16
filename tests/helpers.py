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

# These live in their own importable module (not a test file or conftest.py) so they can be pickled and sent to
# multiprocessing workers under the spawn/forkserver start methods. pyproject.toml puts tests/ on sys.path.

import importlib
import os
import sys
import time


def total(values):
    """Fitness is the sum of the values, which makes good and bad harmonies trivial to construct by hand."""
    return sum(values)


def excess(values):
    """Violation is how far the sum exceeds 10."""
    return max(0, sum(values) - 10)


def nan(values):
    """An invalid fitness."""
    return float('nan')


def stop_flag_value():
    """Run in a worker process: return the value of the stop flag the worker's pyharmonysearch.search module holds."""
    return importlib.import_module('pyharmonysearch.search')._stop_flag.value


def fail_in_one_run(values):
    """
        NaN in whichever run calls this first, in any process, and the sum of the values in every other run. The file
        named by the FAIL_ONCE_FILE environment variable records that the failure has happened.
    """
    try:
        os.close(os.open(os.environ['FAIL_ONCE_FILE'], os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return sum(values)
    return float('nan')


def announce_and_sleep(values):
    """Print a line, so a test knows a run has started, then take far longer than any test should."""
    print('in fitness', flush=True)
    time.sleep(60)
    return 0


def exit_process(values):
    """End the worker process at once, as a crash or the operating system's out-of-memory killer would."""
    os._exit(1)


class NeedsTwoArguments(Exception):
    """An exception that pickles but can't be unpickled, because unpickling calls it with one argument."""

    def __init__(self, a, b):
        super().__init__(a)


def raise_needs_two_arguments(values):
    raise NeedsTwoArguments('bad', 'fitness')


def raise_local_exception(values):
    class Local(Exception):  # can't be pickled, since pickle can't find it by name
        pass

    raise Local('bad fitness')


def exit_3(values):
    sys.exit(3)


def _refuse():
    raise RuntimeError('refusing to unpickle')


class Unloadable(float):
    """A number that pickles but can't be unpickled."""

    def __reduce__(self):
        return _refuse, ()


class Unpicklable(float):
    """A number that can't be pickled."""

    def __reduce__(self):
        raise TypeError('refusing to pickle')


def unloadable(values):
    return Unloadable(1)


def unpicklable(values):
    return Unpicklable(1)


class ScriptedRandom:

    """
        Stands in for random.Random, returning scripted values in order. Any draw that isn't scripted raises
        StopIteration, so a test can also check that no random numbers are drawn. Records each integer draw's bounds.
    """

    def __init__(self, randoms=(), integers=()):
        self.randoms = iter(randoms)
        self.integers = iter(integers)
        self.bounds = []

    def random(self):
        return next(self.randoms)

    def uniform(self, a, b):
        return a + (b - a) * next(self.randoms)

    def randrange(self, n):
        self.bounds.append((0, n - 1))
        return next(self.integers)

    def randint(self, a, b):
        self.bounds.append((a, b))
        return next(self.integers)
