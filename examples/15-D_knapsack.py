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

# The 0/1 knapsack problem: given items that each have a weight and a profit, pick the subset of items with the largest
# total profit whose total weight doesn't exceed the knapsack's capacity. Each item is either taken whole or left out
# (hence 0/1). It's a classic NP-hard combinatorial problem: n items have 2^n possible subsets. This instance has 15.
#
#     maximize sum(p_i * x_i)
#     subject to sum(w_i * x_i) <= 750, x_i in {0, 1}
#     The maximum is 1458 (weight 749) at x = (1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1).
#
# This example demonstrates a purely discrete (binary) problem with a constraint. The violation function returns the
# excess weight, and harmonies are compared with Deb's feasibility rules: any selection that fits beats any that
# doesn't, and between overweight selections, the lighter one wins. With only 2^15 possible selections, the instance is
# small enough to brute-force, so the optimum above is known to be the true optimum.
#
# Reference: instance P07 (from Kreher and Stinson) in John Burkardt's KNAPSACK_01 test data, archived at
# https://web.archive.org/web/20210227021549/https://people.sc.fsu.edu/~jburkardt/datasets/knapsack_01/knapsack_01.html.

from pyharmonysearch import Discrete, harmony_search

CAPACITY = 750
WEIGHTS = (70, 73, 77, 80, 82, 87, 90, 94, 98, 106, 110, 113, 115, 118, 120)
PROFITS = (135, 139, 149, 150, 156, 163, 173, 184, 192, 201, 210, 214, 221, 229, 240)


def fitness(values):
    return sum(p * x for p, x in zip(PROFITS, values, strict=True))


def weight(values):
    return sum(w * x for w, x in zip(WEIGHTS, values, strict=True))


def violation(values):
    return max(0, weight(values) - CAPACITY)


variables = [Discrete((0, 1))] * len(WEIGHTS)  # every item is either left out (0) or packed (1)

settings = {
    'maximize': True,
    'hms': 20,  # a smaller memory than the default 30 converges faster
    'hmcr': 0.95,  # mostly recombine the memory's selections, with few random bits
    'par': 0.1,  # a pitch adjustment flips a bit, so a high par mostly breaks up good selections
    'mpai': 1,  # with only 2 values, 1 is enough to flip the bit
    'max_imp': 10000,
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, violation=violation, **settings, num_runs=40)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
    print(f'Selected items: {[i + 1 for i, x in enumerate(result.best.values) if x]}')
    print(f'Total weight: {weight(result.best.values)}')
