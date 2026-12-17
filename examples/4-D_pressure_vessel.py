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

# The pressure vessel design problem: a cylindrical vessel is capped at both ends by hemispherical heads. Choose the
# shell thickness, head thickness, inner radius, and length of the cylindrical section to minimize the total cost of
# material, forming, and welding. The thicknesses are discrete because steel plate only comes in multiples of 0.0625 in.
# The constraints set minimum shell and head thicknesses relative to the radius (the ASME pressure vessel code limits),
# require a working volume of at least 1,296,000 in^3 (750 ft^3), and cap the length at 240 in.
#
#     minimize f = 0.6224*x1*x3*x4 + 1.7781*x2*x3^2 + 3.1661*x1^2*x4 + 19.84*x1^2*x3
#
#     subject to:
#
#         g1 = -x1 + 0.0193*x3 <= 0
#         g2 = -x2 + 0.00954*x3 <= 0
#         g3 = -pi*x3^2*x4 - (4/3)*pi*x3^3 + 1296000 <= 0
#         g4 = x4 - 240 <= 0  (never violated here because x4 <= 200, but kept for fidelity to the literature)
#
#     where x1 = Ts (shell thickness) and x2 = Th (head thickness) are in {0.0625, 0.125, ..., 99 * 0.0625}, and
#     x3 = R (inner radius) and x4 = L (length) are continuous with 10 <= R, L <= 200.
#
# The best known minimum is about 6059.714 at (0.8125, 0.4375, 42.098446, 176.636596). It lies exactly on the g1 and g3
# boundaries, so rounded values of R and L may be slightly infeasible.
#
# This example demonstrates mixed discrete and continuous variables and inequality constraints. The violation function
# returns the total amount by which a design breaks the constraints, and harmonies are compared with Deb's feasibility
# rules: any feasible design beats any infeasible one, and between infeasible designs, the smaller violation wins. g3 is
# in cubic inches, so it and g4 are divided by their limits before summing; otherwise g3 would swamp the others. A
# typical single run ends about 15% above the best known value, so the example takes the best of 200 runs, which
# usually comes within 1%, and then uses that run's seed to repeat it on its own.
#
# Reference: E. Sandgren, Journal of Mechanical Design, 1990. Solved with HS in K. S. Lee and Z. W. Geem, Computer
# Methods in Applied Mechanics and Engineering, 2005 (they reported 7198.433; the best known value is from later work).

from math import pi

from pyharmonysearch import Continuous, Discrete, harmony_search


def fitness(values):
    ts, th, r, length = values
    return 0.6224 * ts * r * length + 1.7781 * th * r ** 2 + 3.1661 * ts ** 2 * length + 19.84 * ts ** 2 * r


def constraints(values):
    """Return the constraint values g1-g4. The design is feasible if all of them are <= 0."""
    ts, th, r, length = values
    return (
        -ts + 0.0193 * r,
        -th + 0.00954 * r,
        -pi * r ** 2 * length - (4 / 3) * pi * r ** 3 + 1296000,
        length - 240,
    )


def violation(values):
    """Sum of the constraint violations, with g3 and g4 divided by their limits so that g3 doesn't dominate."""
    g1, g2, g3, g4 = constraints(values)
    return max(0, g1) + max(0, g2) + max(0, g3) / 1296000 + max(0, g4) / 240


thicknesses = Discrete([0.0625 * k for k in range(1, 100)])
variables = [thicknesses, thicknesses, Continuous(10, 200), Continuous(10, 200)]

settings = {
    'hms': 10,  # a small memory converges fast, and the 200 runs make up for the runs that converge badly
    'hmcr': 0.8,
    'par': 0.4,
    'mpap': 0.02,  # small moves, since the optimum lies on the g1 and g3 boundaries
    'mpai': 2,
    'max_imp': 10000,
}

if __name__ == '__main__':
    result = harmony_search(fitness, variables, violation=violation, **settings, num_runs=200)
    print(f'Elapsed time: {result.elapsed_time}')
    print(f'Best harmony: {result.best.values}')
    print(f'Best fitness: {result.best.fitness}')
    print(f'Feasible: {result.best.feasible}')
    print('Best known: 6059.714 at (0.8125, 0.4375, 42.098446, 176.636596)')

    # Every run's seed is recorded, so the best run can be repeated on its own, for example to study its history.
    best_run = next(run for run in result.runs if run.best == result.best)
    repeat = harmony_search(fitness, variables, violation=violation, **settings, seed=best_run.seed, num_runs=1)
    print(f'Best run repeated with seed={best_run.seed}: best fitness {repeat.best.fitness}, '
          f'same harmony: {repeat.best == best_run.best}')
    print(f'To repeat all {len(result.runs)} runs: seed={result.seed}')
