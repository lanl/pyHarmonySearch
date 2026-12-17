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

import pickle
from types import SimpleNamespace

import pytest
from helpers import ScriptedRandom

from pyharmonysearch import Continuous, Discrete, Fixed

DOWN, UP = 0.1, 0.9  # coin flips: random() < 0.5 moves down


def settings(mpap=0.5, mpai=2):
    return SimpleNamespace(mpap=mpap, mpai=mpai)


# Continuous

@pytest.mark.parametrize(('lower', 'upper'), [(0, 1), (-2.5, 2.5), (3, 3)])
def test_continuous_accepts_finite_ordered_bounds(lower, upper):
    assert Continuous(lower, upper) == Continuous(lower, upper)


@pytest.mark.parametrize(('lower', 'upper', 'error', 'message'), [
    (1, 0, ValueError, 'lower must be <= upper'),
    (float('-inf'), 0, ValueError, 'bounds must be finite'),
    (0, float('inf'), ValueError, 'bounds must be finite'),
    (float('nan'), 0, ValueError, 'bounds must be finite'),
    ('0', 1, TypeError, 'lower must be a real number'),
    (0, None, TypeError, 'upper must be a real number'),
    (False, 1, TypeError, 'lower must be a real number'),
    (-1e308, 1e308, ValueError, 'upper - lower must be finite'),  # it overflows to inf
])
def test_continuous_rejects_bad_bounds(lower, upper, error, message):
    with pytest.raises(error, match=message):
        Continuous(lower, upper)


def test_continuous_sample_is_uniform_within_bounds():
    assert Continuous(2, 6)._sample(ScriptedRandom(randoms=[0.25])) == 3


@pytest.mark.parametrize(('direction', 'r', 'mpap', 'expected'), [
    (DOWN, 0.5, 0.5, 3.0),  # 4 - (4 - 0) * 0.5 * 0.5
    (UP, 0.5, 0.5, 5.5),  # 4 + (10 - 4) * 0.5 * 0.5
    (DOWN, 0.0, 0.5, 4.0),
    (DOWN, 0.9999, 1.0, 0.0004),
    (UP, 0.9999, 1.0, 9.9994),
    (UP, 0.9999, 0.0, 4.0),
])
def test_continuous_adjust_moves_toward_bound(direction, r, mpap, expected):
    rng = ScriptedRandom(randoms=[direction, r])

    assert Continuous(0, 10)._adjust(4.0, rng, settings(mpap=mpap)) == pytest.approx(expected)


@pytest.mark.parametrize('value', [0, 2.5, 10])
def test_continuous_check_accepts_values_within_bounds(value):
    assert Continuous(0, 10)._check(value) == value


@pytest.mark.parametrize(('value', 'error', 'message'), [
    (-0.1, ValueError, r'-0.1 is outside \[0, 10\]'),
    (10.1, ValueError, r'10.1 is outside \[0, 10\]'),
    ('1', TypeError, 'a Continuous value must be a real number'),
    (True, TypeError, 'a Continuous value must be a real number'),
])
def test_continuous_check_rejects_bad_values(value, error, message):
    with pytest.raises(error, match=message):
        Continuous(0, 10)._check(value)


# Discrete

def test_discrete_stores_values_as_a_tuple():
    variable = Discrete([3, 1, 2])

    assert variable.values == (3, 1, 2)
    assert hash(variable) == hash(Discrete((3, 1, 2)))


def test_discrete_keeps_a_range():
    values = range(-10 ** 9, 10 ** 9)

    assert Discrete(values).values is values


@pytest.mark.parametrize(('values', 'error', 'message'), [
    ([], ValueError, 'must not be empty'),
    (range(0), ValueError, 'must not be empty'),
    ([1, 2, 1], ValueError, 'must be unique'),
    ([0, False], ValueError, 'must be unique'),  # equal values, even though they look different
    ([0.0, -0.0], ValueError, 'must be unique'),
    ([1.0, float('nan')], ValueError, 'must not contain NaN'),
    ([[1], [2]], TypeError, 'unhashable'),
    ('abc', TypeError, 'not str'),
    ({1, 2}, TypeError, 'not set'),  # unordered
    (5, TypeError, 'not int'),
    (range(10 ** 30), ValueError, 'at most sys.maxsize values'),  # so len() fails
])
def test_discrete_rejects_bad_values(values, error, message):
    with pytest.raises(error, match=message):
        Discrete(values)


@pytest.mark.parametrize('values', [(10, 20, 30), range(10, 31, 10)], ids=['tuple', 'range'])
def test_discrete_sample_draws_a_random_index(values):
    rng = ScriptedRandom(integers=[2])

    assert Discrete(values)._sample(rng) == 30
    assert rng.bounds == [(0, 2)]


# direction is None where only one direction has room, so no coin flip is drawn. The step drawn is always the largest
# allowed, so the expected bounds show the step is clamped to the value range and never zero.
@pytest.mark.parametrize(('start', 'direction', 'expected_bounds', 'expected'), [
    (2, DOWN, (1, 2), 0),
    (1, DOWN, (1, 1), 0),
    (0, None, (1, 2), 2),  # the first value can only move up
    (2, UP, (1, 2), 4),
    (3, UP, (1, 1), 4),
    (4, None, (1, 2), 2),  # the last value can only move down
])
@pytest.mark.parametrize('values', [(10, 20, 30, 40, 50), range(10, 51, 10)], ids=['tuple', 'range'])
def test_discrete_adjust_always_moves_within_values(values, start, direction, expected_bounds, expected):
    rng = ScriptedRandom(randoms=[] if direction is None else [direction], integers=[expected_bounds[1]])

    assert Discrete(values)._adjust(values[start], rng, settings(mpai=2)) == values[expected]
    assert rng.bounds == [expected_bounds]


@pytest.mark.parametrize(('values', 'mpai'), [((10,), 2), ((10, 20, 30), 0)], ids=['single value', 'mpai 0'])
def test_discrete_adjust_without_room_leaves_value_alone(values, mpai):
    # ScriptedRandom() has nothing scripted, so any draw would raise StopIteration
    assert Discrete(values)._adjust(10, ScriptedRandom(), settings(mpai=mpai)) == 10


@pytest.mark.parametrize(('values', 'value', 'expected'), [
    ((0.5, 1, 'a'), 1.0, 1),  # replaced by the stored value
    ((0.5, 1, 'a'), 'a', 'a'),
    ((0, 1), False, 0),  # False == 0
    (range(5), 3, 3),
    (range(5), True, 1),
])
def test_discrete_check_returns_the_stored_value(values, value, expected):
    checked = Discrete(values)._check(value)

    assert checked == expected
    assert type(checked) is type(expected)


@pytest.mark.parametrize(('values', 'value'), [
    ((1, 2), 3),
    ((1, 2), [1]),  # unhashable
    (range(5), 5),
    (range(5), 3.0),  # a float is never looked up in a range
    (range(5), 'a'),
])
def test_discrete_check_rejects_other_values(values, value):
    with pytest.raises(ValueError, match='is not one of the values'):
        Discrete(values)._check(value)


# Fixed

def test_fixed_sample_draws_nothing():
    assert Fixed('x')._sample(ScriptedRandom()) == 'x'


def test_fixed_check_returns_the_fixed_value():
    checked = Fixed(1)._check(1.0)

    assert checked == 1
    assert type(checked) is int  # the fixed value itself, not the equal value given

    with pytest.raises(ValueError, match='does not equal the fixed value'):
        Fixed(1)._check(2)


def test_fixed_check_accepts_its_own_nan():
    nan = float('nan')

    assert Fixed(nan)._check(nan) is nan


# All variables

@pytest.mark.parametrize('variable', [Continuous(0, 1), Discrete([0.5, 'a']), Discrete(range(3)), Fixed(2)])
def test_variables_pickle_round_trip(variable):
    copy = pickle.loads(pickle.dumps(variable))
    value = variable._sample(ScriptedRandom(randoms=[0.5], integers=[1]))

    assert copy == variable
    assert copy._check(value) == value  # the Discrete lookup dict, which isn't compared, survives too
