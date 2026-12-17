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
# This example demonstrates continuous variables and a seed: the search makes the same random choices every time, so it
# always prints the same result. Expect a run with these settings to get within about 0.01 of 4: a pitch adjustment
# moves a value by up to mpap of its distance to a bound, about 1000 here, so with mpap = 0.25, moves fine enough to pin
# down (0, -1) are rare. The other 2-D examples use mpap = 0.01 and get within about 1e-5.

from pyharmonysearch import Continuous, harmony_search


def fitness(values):
    x, y = values
    return -(x ** 2 + (y + 1) ** 2) + 4


variables = [Continuous(-1000, 1000), Continuous(-1000, 1000)]

# 1.x's example settings, kept so the seeded result matches 1.5.0's. A large memory and a low hmcr explore the wide
# bounds, and a large mpap takes big steps across them, but refines poorly.
settings = {
    'maximize': True,
    'hms': 100,
    'hmcr': 0.75,
    'par': 0.5,
    'mpap': 0.25,
    'max_imp': 50000,
    'seed': 8675309,
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, **settings)  # one run, which reproduces 1.5.0's result exactly
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
