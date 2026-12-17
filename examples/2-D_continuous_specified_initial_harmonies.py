#!/usr/bin/env python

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
    WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
    THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# Maximize f(x, y) = -(x^2 + (y + 1)^2) + 4 with continuous x and y in [-1000, 1000]. The maximum is 4 at (0, -1).
#
# This example demonstrates supplying the initial harmony memory: hms rows of values, here random integers, instead of
# letting the search draw them. In practice, this lets a search start from known good solutions, such as a previous
# search's final memory ([harmony.values for harmony in run.memory]). The same seed generates the initial harmonies and
# seeds the search, so the result is the same every time.

import random

from pyharmonysearch import Continuous, harmony_search


def fitness(values):
    x, y = values
    return -(x ** 2 + (y + 1) ** 2) + 4


variables = [Continuous(-1000, 1000), Continuous(-1000, 1000)]

settings = {
    'hms': 30,  # the default, given here because initial_harmonies needs exactly hms rows
    'maximize': True,
    'mpap': 0.01,  # small moves (see 2-D_continuous_seed.py), so values close in on the optimum
    'max_imp': 50000,  # 5 times the default, to refine the optimum to about 5 decimal places
    'seed': 8675309,
}

if __name__ == '__main__':
    rng = random.Random(settings['seed'])
    initial_harmonies = [[rng.randint(-1000, 1000) for _ in variables] for _ in range(settings['hms'])]
    result = harmony_search(fitness, variables, **settings, initial_harmonies=initial_harmonies)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
