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

# The Rastrigin function is a standard benchmark for global optimizers. It is a bowl (the x^2 term) overlaid with a
# cosine "egg-crate" ripple that puts a local minimum near every integer point, roughly 11^n of them within the bounds.
# Greedy or local methods get stuck in one of these, so a global method must escape them.
#
#     minimize 10n + sum_i (x_i^2 - 10 cos(2 pi x_i)), where -5.12 <= x_i <= 5.12
#     The minimum is 0 at x = (0, ..., 0).
#
# This example demonstrates a configurable number of dimensions n (NUM_DIMENSIONS), tuning for a multimodal problem, and
# printing convergence from a run's history. The global minimum's basin is only about 1 wide (|x_i| < 0.5), so the
# setting that matters is mpap: with the default 0.1, a pitch adjustment can move a value by up to about 0.5, so values
# keep jumping out of the basin and about half the runs end above 0.5. With 0.02, the moves are small enough to settle.
#
# Reference: H. Mühlenbein, M. Schomisch, and J. Born, Parallel Computing, 1991.

from math import cos, pi

from pyharmonysearch import Continuous, harmony_search

NUM_DIMENSIONS = 10


def fitness(values):
    return 10 * len(values) + sum(x ** 2 - 10 * cos(2 * pi * x) for x in values)


variables = [Continuous(-5.12, 5.12)] * NUM_DIMENSIONS

settings = {
    'hms': 30,
    'hmcr': 0.9,
    'par': 0.3,
    'mpap': 0.02,  # see above
    'max_imp': 50000,  # 10 dimensions need more improvisations than the default 10000
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, **settings, num_runs=20)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')

    # show the convergence of the run that found the best harmony, using about every 10th of its history snapshots
    best_run = next(i for i, run in enumerate(result.runs) if run.best == result.best)
    history = result.runs[best_run].history
    print(f'Convergence of run {best_run}:')
    step = max(1, len(history) // 10)
    for generation in sorted({*range(0, len(history), step), len(history) - 1}):
        best_fitness = min(harmony.fitness for harmony in history[generation])
        print(f'  After {generation * settings["hms"]} improvisations: best fitness {best_fitness}')
