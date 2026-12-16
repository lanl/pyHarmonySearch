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

import importlib.util
from pathlib import Path

import pytest

from pyharmonysearch import harmony_search

EXAMPLES = sorted((Path(__file__).parent.parent / 'examples').glob('*.py'))


def load_example(path):
    # The file names aren't valid module names. Loading under a different name means __name__ != '__main__', so the
    # example's own search doesn't run.
    spec = importlib.util.spec_from_file_location(f'example_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('path', EXAMPLES, ids=[path.name for path in EXAMPLES])
def test_example_runs(path):
    example = load_example(path)
    violation = getattr(example, 'violation', None)
    settings = {**example.settings, 'max_imp': 2 * example.settings.get('hms', 30)}  # the real budgets take minutes

    result = harmony_search(example.fitness, example.variables, violation=violation, **settings, num_runs=1,
                            num_processes=1)

    assert 'num_runs' not in example.settings  # the example passes num_runs itself
    for harmony in result.runs[0].memory:
        assert harmony.fitness == example.fitness(harmony.values)
        assert harmony.violation == (0 if violation is None else violation(harmony.values))
        for variable, value in zip(example.variables, harmony.values, strict=True):
            assert variable._check(value) == value
