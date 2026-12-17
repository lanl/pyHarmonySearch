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

# Tests of a single run: the improvisation operators, the harmony memory, Deb's ordering, and the history.

import importlib
import math
from decimal import Decimal
from fractions import Fraction
from random import Random

import pytest
from helpers import ScriptedRandom, excess, total

from pyharmonysearch import Continuous, Discrete, Fixed, Harmony

search = importlib.import_module('pyharmonysearch.search')


def run(variables, *, rng=None, initial=None, fitness=total, violation=None, maximize=True, hms=3, max_imp=0,
        hmcr=0.5, par=0.5, mpap=0.5, mpai=1, seed=0):
    settings = search._Settings(maximize=maximize, hms=hms, hmcr=hmcr, par=par, mpap=mpap, mpai=mpai, max_imp=max_imp)
    initial = None if initial is None else tuple(tuple(row) for row in initial)
    return search._run(fitness, violation, tuple(variables), settings, initial, seed, rng)


def sphere(values):
    return sum((x - c) ** 2 for x, c in zip(values, (1.0, -2.0, 3.0), strict=True))


# Improvisation. Each test starts from a memory of [0], [5], [3] and makes one improvisation, recorded from the values
# passed to fitness.

INITIAL = [[0], [5], [3]]


def improvise(variable, rng, **settings):
    evaluated = []

    def fitness(values):
        evaluated.append(values)
        return 0

    run([variable], rng=rng, initial=INITIAL, fitness=fitness, max_imp=1, **settings)
    return evaluated[-1][0]


def test_random_selection():
    # random() >= hmcr, then uniform's draw
    assert improvise(Continuous(0, 10), ScriptedRandom(randoms=[0.5, 0.25]), hmcr=0.5) == 2.5


def test_memory_consideration_without_pitch_adjustment():
    # random() < hmcr, memory slot 1, then random() >= par
    rng = ScriptedRandom(randoms=[0.4, 0.5], integers=[1])

    assert improvise(Continuous(0, 10), rng, hmcr=0.5, par=0.5) == 5
    assert rng.bounds == [(0, 2)]


def test_memory_consideration_with_pitch_adjustment():
    # random() < hmcr, memory slot 2, random() < par, then the adjustment: up by (10 - 3) * 0.5 * 0.5
    rng = ScriptedRandom(randoms=[0.4, 0.4, 0.9, 0.5], integers=[2])

    assert improvise(Continuous(0, 10), rng, hmcr=0.5, par=0.5, mpap=0.5) == 4.75


def test_discrete_improvisation_uses_the_discrete_operators():
    # memory slot 1 (value 5), pitch adjusted down by 2
    rng = ScriptedRandom(randoms=[0.4, 0.4, 0.1], integers=[1, 2])

    assert improvise(Discrete(range(10)), rng, mpai=2) == 3


def test_fixed_variable_draws_no_random_numbers():
    # The draws for the two Continuous variables: random() >= hmcr, then uniform's draw, for each. Fixed(7) between
    # them takes none, or the second variable would get the wrong ones (and the last draw would raise StopIteration).
    rng = ScriptedRandom(randoms=[0.5, 0.25, 0.5, 0.75])
    evaluated = []

    run([Continuous(0, 10), Fixed(7), Continuous(0, 10)], rng=rng, initial=[[0, 7, 0]] * 3,
        fitness=lambda values: evaluated.append(values) or 0, max_imp=1, hmcr=0.5)

    assert evaluated[-1] == (2.5, 7, 7.5)


@pytest.mark.parametrize(('hmcr', 'par', 'considered', 'adjusted'), [(0, 0, False, False), (1, 0, True, False),
                                                                     (1, 1, True, True)])
def test_hmcr_and_par_of_0_and_1_are_deterministic(hmcr, par, considered, adjusted):
    # random() is in [0, 1), so rates of 0 and 1 always or never take each branch. Minimizing, a memory of [5] stays
    # put only when every improvisation copies it unchanged (a duplicate); random selection and pitch adjustment (with
    # mpap 1) soon find a lower value.
    memory = run([Continuous(0, 10)], rng=Random(0), initial=[[5]], hms=1, max_imp=20, hmcr=hmcr, par=par, mpap=1,
                 maximize=False).memory

    assert (memory[0].values == (5,)) == (considered and not adjusted)


def test_initial_memory_is_random_without_initial_harmonies():
    rng = ScriptedRandom(randoms=[0.1, 0.2, 0.3], integers=[4, 5, 6])

    memory = run([Continuous(0, 10), Discrete(range(10)), Fixed('f')], rng=rng, fitness=len).memory

    assert [harmony.values for harmony in memory] == [(1.0, 4, 'f'), (2.0, 5, 'f'), (3.0, 6, 'f')]


def test_initial_memory_is_not_deduplicated():
    assert [harmony.values for harmony in run([Fixed(1)]).memory] == [(1,)] * 3


def test_hms_larger_than_the_number_of_possible_harmonies():
    memory = run([Discrete((0, 1))] * 2, rng=Random(0), hms=10, max_imp=200).memory

    assert len(memory) == 10
    assert max(memory, key=lambda harmony: harmony.fitness).values == (1, 1)


# Evaluation

def test_each_run_makes_hms_plus_max_imp_evaluations():
    calls = []

    def fitness(values):
        calls.append(values)
        return 0

    run([Continuous(0, 1)], rng=Random(0), fitness=fitness, hms=4, max_imp=10)

    assert len(calls) == 14


def test_violation_is_called_after_fitness_on_the_same_values():
    calls = []

    def fitness(values):
        calls.append(('fitness', values))
        return 0

    def violation(values):
        assert calls[-1] == ('fitness', values)
        assert calls[-1][1] is values
        calls.append(('violation', values))
        return 0

    run([Continuous(0, 1)], rng=Random(0), fitness=fitness, violation=violation, max_imp=5)

    assert [name for name, _ in calls] == ['fitness', 'violation'] * 8


def test_harmonies_record_fitness_and_violation():
    memory = run([Continuous(0, 20)], initial=[[0], [15], [12]], violation=excess,
                 fitness=lambda values: -values[0]).memory

    assert memory == (Harmony((0,), 0, 0), Harmony((15,), -15, 5), Harmony((12,), -12, 2))


@pytest.mark.parametrize('fitness', [float('inf'), float('-inf')])
def test_infinite_fitness_is_allowed(fitness):
    assert run([Fixed(0)], fitness=lambda values: fitness).best.fitness == fitness


def test_huge_int_fitness_is_allowed():
    assert run([Fixed(0)], fitness=lambda values: 10 ** 400).best.fitness == 10 ** 400


@pytest.mark.parametrize('fitness', [math.nan, Decimal('NaN')])
def test_nan_fitness_raises(fitness):
    with pytest.raises(ValueError, match='fitness returned NaN'):
        run([Fixed(0)], fitness=lambda values: fitness)


def test_fitness_that_cannot_be_checked_raises():
    with pytest.raises(ValueError, match=r"fitness returned Decimal\('sNaN'\).*isn't a valid number"):
        run([Fixed(0)], fitness=lambda values: Decimal('sNaN'))


@pytest.mark.parametrize('fitness', [True, Decimal(1), Fraction(1, 3)])
def test_other_numeric_fitness_types_are_allowed(fitness):
    assert run([Fixed(0)], fitness=lambda values: fitness).best.fitness == fitness


@pytest.mark.parametrize(('name', 'returned'), [('fitness', None), ('fitness', '1'), ('violation', None)])
def test_non_numeric_results_raise(name, returned):
    functions = {'fitness': lambda values: 0, 'violation': lambda values: 0, name: lambda values: returned}

    with pytest.raises(TypeError, match=f'{name} must return a number, got {returned!r}'):
        run([Fixed(0)], **functions)


@pytest.mark.parametrize('violation', [-1, -0.001, math.nan, Decimal('NaN')])
def test_invalid_violation_raises(violation):
    with pytest.raises(ValueError, match='violation must return a number >= 0'):
        run([Fixed(0)], violation=lambda values: violation)


# Harmony memory

def memory(*harmonies, maximize=True):
    return search._Memory([Harmony(*harmony) for harmony in harmonies], maximize)


@pytest.mark.parametrize(('maximize', 'candidate', 'replaced'), [
    (True, ((4,), 4), 0),  # better than the worst replaces the worst
    (False, ((2,), 2), 1),
    (True, ((0,), 0), None),  # worse than the worst is discarded
    (False, ((9,), 9), None),
    (True, ((2,), 1), None),  # ties with the worst are discarded
    (False, ((2,), 5), None),
    (True, ((5,), 6), None),  # values already in memory are discarded, even with a better fitness
    (False, ((1,), 0), None),
])
def test_memory_replaces_the_worst_with_a_better_harmony(maximize, candidate, replaced):
    original = [((1,), 1), ((5,), 5), ((3,), 3)]
    m = memory(*original, maximize=maximize)

    m.add(Harmony(*candidate))

    expected = [Harmony(*harmony) for harmony in original]
    if replaced is not None:
        expected[replaced] = Harmony(*candidate)
    assert m.harmonies == expected


# Deb's rules: feasible beats infeasible, lower violation beats higher, and fitness decides between equal violations.
@pytest.mark.parametrize('maximize', [True, False], ids=['maximize', 'minimize'])
@pytest.mark.parametrize(('worst', 'candidate', 'replaces'), [
    ((10, 1), (-10, 0), True),  # feasible beats infeasible, whatever the fitness
    ((10, 0), (1000, 1), False),
    ((10, 3), (-10, 2), True),  # between infeasible harmonies, lower violation wins, whatever the fitness
    ((-10, 2), (10, 3), False),
])
def test_memory_orders_by_deb_rules(maximize, worst, candidate, replaces):
    sign = 1 if maximize else -1  # the fitness values above are written for maximizing
    m = memory(((0,), 100 * sign, 0), ((1,), worst[0] * sign, worst[1]), maximize=maximize)

    m.add(Harmony((2,), candidate[0] * sign, candidate[1]))

    assert (m.harmonies[1].values == (2,)) == replaces


@pytest.mark.parametrize(('maximize', 'replaces'), [(True, True), (False, False)])
def test_fitness_breaks_ties_between_equal_violations(maximize, replaces):
    m = memory(((0,), 0, 0), ((1,), 1, 2), maximize=maximize)

    m.add(Harmony((2,), 2, 2))

    assert (m.harmonies[1].values == (2,)) == replaces


def test_memory_replaces_the_first_of_tied_worst_harmonies():
    m = memory(((0,), 1), ((1,), 1), ((2,), 1))

    m.add(Harmony((3,), 2))
    m.add(Harmony((4,), 2))

    assert [harmony.values for harmony in m.harmonies] == [(3,), (4,), (2,)]


@pytest.mark.parametrize(('maximize', 'expected'), [(True, (5,)), (False, (1,))])
def test_best_is_the_best_harmony(maximize, expected):
    assert run([Continuous(0, 10)], initial=[[1], [5], [3]], maximize=maximize).best.values == expected


def test_best_prefers_feasible_and_keeps_the_first_on_ties():
    harmonies = [Harmony((0,), 9, 1), Harmony((1,), 2), Harmony((2,), 2), Harmony((3,), 1, 0.5)]

    assert search._best(harmonies, maximize=True) is harmonies[1]


# History

@pytest.mark.parametrize(('hms', 'max_imp', 'expected_snapshots'), [(3, 6, 3), (3, 7, 3), (3, 2, 1), (1, 0, 1)])
def test_history_has_a_snapshot_every_hms_improvisations(hms, max_imp, expected_snapshots):
    history = run([Continuous(0, 10)], rng=Random(0), hms=hms, max_imp=max_imp).history

    assert len(history) == expected_snapshots
    assert all(isinstance(snapshot, tuple) and len(snapshot) == hms for snapshot in history)


def test_history_snapshots_are_not_changed_by_later_improvisations():
    # Regression test for #16. Maximizing, the six random selections 0.1, ..., 0.6 each beat the worst harmony and
    # replace it, so the memory changes after every improvisation, but each snapshot keeps the memory as it was.
    rng = ScriptedRandom(randoms=[r for i in range(1, 7) for r in (0.5, i / 10)])  # random() >= hmcr, then uniform's

    result = run([Continuous(0, 1)], rng=rng, initial=[[-1], [-2], [-3]], max_imp=6, hmcr=0)

    assert [[harmony.values[0] for harmony in snapshot] for snapshot in result.history] == [
        [-1, -2, -3],
        [0.3, 0.2, 0.1],  # 0.1 replaced -3, 0.2 replaced -2, then 0.3 replaced -1
        [0.6, 0.5, 0.4],
    ]


def test_history_shares_harmonies_with_memory():
    result = run([Continuous(0, 10)], rng=Random(0), max_imp=6)

    assert all(a is b for a, b in zip(result.history[-1], result.memory, strict=True))


# Search quality

@pytest.mark.parametrize('maximize', [True, False], ids=['maximize', 'minimize'])
def test_run_converges_to_interior_optimum(maximize):
    fitness = (lambda values: -sphere(values)) if maximize else sphere

    best = run([Continuous(-10, 10)] * 3, rng=Random(0), fitness=fitness, maximize=maximize, hms=10, max_imp=1000,
               hmcr=0.9, par=0.3, mpap=0.1).best

    assert best.values == pytest.approx((1.0, -2.0, 3.0), abs=0.25)
    assert abs(best.fitness) < 0.05


# Fitness ranges from 0 + 0 + 5 = 5 to 10 + 4 + 5 = 19.
@pytest.mark.parametrize(('maximize', 'expected'), [(True, (10, 4, 5)), (False, (0, 0, 5))],
                         ids=['maximize', 'minimize'])
def test_run_optimizes_mixed_variables_within_bounds(maximize, expected):
    variables = [Continuous(0, 10), Discrete(range(5)), Fixed(5)]

    result = run(variables, rng=Random(0), maximize=maximize, hms=5, max_imp=2000, hmcr=0.75, mpai=2)

    assert result.best.values == pytest.approx(expected, abs=0.1)
    for harmony in result.memory:
        assert 0 <= harmony.values[0] <= 10
        assert harmony.values[1] in range(5)
        assert harmony.values[2] == 5


def test_violation_steers_the_search_to_the_feasible_region():
    # maximize the sum subject to sum <= 10
    best = run([Continuous(0, 10)] * 3, rng=Random(0), violation=excess, hms=10, max_imp=2000).best

    assert best.feasible
    assert best.fitness == pytest.approx(10, abs=0.1)
