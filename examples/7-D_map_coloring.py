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
    WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

# Map coloring: color each of Australia's 7 states and territories red, green, or blue so that no two neighbors share
# a color. As an optimization, minimize the number of neighboring pairs that share a color. The minimum is 0, reached
# by 18 of the 3^7 = 2187 colorings (6 for the mainland, times 3 for Tasmania, which has no neighbors).
#
# This example demonstrates Discrete variables with non-numeric values (here, color names) and running several cheap
# searches in this process with num_processes=1. The colors have no natural order, so pitch adjustment just moves a
# color to the one next to it in the list, an arbitrary but harmless change.
#
# Reference: S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 3rd ed., 2010, Section 6.1.

from pyharmonysearch import Discrete, harmony_search

REGIONS = ('WA', 'NT', 'SA', 'Q', 'NSW', 'V', 'T')
NEIGHBORS = (('WA', 'NT'), ('WA', 'SA'), ('NT', 'SA'), ('NT', 'Q'), ('SA', 'Q'), ('SA', 'NSW'), ('SA', 'V'),
             ('Q', 'NSW'), ('NSW', 'V'))


def fitness(values):
    colors = dict(zip(REGIONS, values, strict=True))
    return sum(colors[a] == colors[b] for a, b in NEIGHBORS)


variables = [Discrete(['red', 'green', 'blue'])] * len(REGIONS)

settings = {
    'max_imp': 1000,  # plenty for 2187 possible colorings
}

if __name__ == '__main__':
    # each run takes milliseconds, less than starting a pool of worker processes would, so run them all here
    result = harmony_search(fitness, variables, **settings, num_runs=20, num_processes=1)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {dict(zip(REGIONS, result.best.values, strict=True))}')
    print(f'Best fitness: {result.best.fitness}')
    print(f'Runs that found a proper coloring: {sum(run.best.fitness == 0 for run in result.runs)} of {len(result.runs)}')
