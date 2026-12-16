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

# Solve this system of linear equations, which originally came from a (now defunct) Yahoo Answers question:
#
#     A + 2B + 3C + 2D = 19.968
#     -B + C = -1.15
#     2B - 3C + D = 4.624
#     3B + C + 2D + E = 22.312
#     2D + E = 15.882
#
# as a minimization: the fitness is the sum of the absolute residuals, |A + 2B + 3C + 2D - 19.968| + ... +
# |2D + E - 15.882|, with each variable continuous in [-100, 100]. The minimum is 0 at the solution, A = 7.805,
# B = 1.895, C = 0.745, D = 3.069, E = 9.744.
#
# This example demonstrates minimization, the default, and is quite a bit more computationally expensive than the
# others. Stochastically solving a linear system is a bad idea in practice; this is just a toy example.

from pyharmonysearch import Continuous, harmony_search


def fitness(values):
    a, b, c, d, e = values
    return (abs(a + 2 * b + 3 * c + 2 * d - 19.968) +
            abs(-b + c + 1.15) +
            abs(2 * b - 3 * c + d - 4.624) +
            abs(3 * b + c + 2 * d + e - 22.312) +
            abs(2 * d + e - 15.882))


variables = [Continuous(-100, 100)] * 5

settings = {
    'hms': 250,
    'hmcr': 0.75,
    'par': 0.5,
    'mpap': 0.5,
    'max_imp': 500000,
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, **settings, num_runs=20)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
