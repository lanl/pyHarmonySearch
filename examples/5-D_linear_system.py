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

# Solve this system of linear equations:
#
#     4A + B + E = 42.859
#     A + 5B + C = 18.025
#     B + 4C + D = 7.944
#     C + 5D + E = 25.834
#     A + D + 4E = 49.85
#
# as a minimization: the fitness is the sum of the absolute residuals, |4A + B + E - 42.859| + ... +
# |A + D + 4E - 49.85|, with each variable continuous in [-100, 100]. The minimum is 0 at the solution, A = 7.805,
# B = 1.895, C = 0.745, D = 3.069, E = 9.744.
#
# This example demonstrates minimization, the default. The system is well-conditioned (each equation is dominated by
# a different variable), so a small fitness means values close to the solution, and pitch adjustment's small moves can
# close in on it. Stochastically solving a linear system is a bad idea in practice; this is just a toy example.

from pyharmonysearch import Continuous, harmony_search

SOLUTION = (7.805, 1.895, 0.745, 3.069, 9.744)


def fitness(values):
    a, b, c, d, e = values
    return (abs(4 * a + b + e - 42.859) +
            abs(a + 5 * b + c - 18.025) +
            abs(b + 4 * c + d - 7.944) +
            abs(c + 5 * d + e - 25.834) +
            abs(a + d + 4 * e - 49.85))


variables = [Continuous(-100, 100)] * 5

settings = {
    'hms': 30,
    'hmcr': 0.95,  # rarely draw at random: a random value in [-100, 100] is almost always far from the solution
    'par': 0.3,
    'mpap': 0.002,  # moves of up to 0.2% of the distance to a bound, fine enough to close in on the solution
    'max_imp': 50000,  # small moves need many improvisations
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, **settings, num_runs=20)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
    print(f'Solution: {SOLUTION}')
