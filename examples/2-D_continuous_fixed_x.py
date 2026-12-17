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

# Maximize f(x, y) = -(x^2 + (y + 1)^2) + 4 with x fixed at 0.5 and continuous y in [-1000, 1000]. With x free, the
# maximum is 4 at (0, -1); with x fixed, it's 3.75 at (0.5, -1).
#
# This example demonstrates a Fixed variable, which holds a parameter constant without changing the fitness function.

from pyharmonysearch import Continuous, Fixed, harmony_search


def fitness(values):
    x, y = values
    return -(x ** 2 + (y + 1) ** 2) + 4


variables = [Fixed(0.5), Continuous(-1000, 1000)]

settings = {
    'maximize': True,
    'mpap': 0.01,  # small moves (see 2-D_continuous_seed.py), so values close in on the optimum
    'max_imp': 50000,  # 5 times the default, to refine the optimum to about 5 decimal places
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, **settings, num_runs=20)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
