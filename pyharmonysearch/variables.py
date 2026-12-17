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

# The decision variables of a problem. Each harmony has one value per variable, in the order the variables are given to
# harmony_search().
#
# _sample() draws a random value (random selection), _adjust() moves a value taken from memory (pitch adjustment), and
# _check() validates a value from initial_harmonies and returns the value to store. These are private and may change, so
# subclassing these classes isn't supported.

import math
import operator
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from numbers import Real
from random import Random
from typing import Any


def _check_real(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real number, not {type(value).__name__}')


@dataclass(frozen=True, slots=True)
class Continuous:

    """
        A real-valued variable in the closed interval [lower, upper]. Both bounds, and upper - lower, must be finite.

        Random selection draws uniformly from the interval. Pitch adjustment is this package's own operator (the 2001
        paper defines no continuous formula): a fair coin picks a direction, and the value moves toward that bound by
        a uniformly random fraction, up to mpap, of its distance to it. For example, with mpap = 0.25, a value adjusted
        down drops by up to 25% of its distance to lower. The value always stays within the bounds.
    """

    lower: float
    upper: float

    def __post_init__(self) -> None:
        _check_real('lower', self.lower)
        _check_real('upper', self.upper)
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError(f'bounds must be finite, got lower={self.lower!r}, upper={self.upper!r}')
        if self.lower > self.upper:
            raise ValueError(f'lower must be <= upper, got lower={self.lower!r}, upper={self.upper!r}')
        if not math.isfinite(self.upper - self.lower):  # otherwise sampling and pitch adjustment would give inf or NaN
            raise ValueError(f'upper - lower must be finite, got lower={self.lower!r}, upper={self.upper!r}')

    def _sample(self, rng: Random) -> float:
        return rng.uniform(self.lower, self.upper)

    def _adjust(self, value: float, rng: Random, settings: Any) -> float:
        # The (distance) * rand * mpap order matches 1.x, so seeded searches reproduce its floats exactly.
        if rng.random() < 0.5:
            return value - (value - self.lower) * rng.random() * settings.mpap
        return value + (self.upper - value) * rng.random() * settings.mpap

    def _check(self, value: Any) -> Any:
        _check_real('a Continuous value', value)
        if not self.lower <= value <= self.upper:
            raise ValueError(f'{value!r} is outside [{self.lower!r}, {self.upper!r}]')
        return value


@dataclass(frozen=True, slots=True)
class Discrete:

    """
        A variable that takes one of a sequence of values, such as allowed plate thicknesses, integers, or categories.
        The values must be unique and hashable, and the order they're given in defines which values are neighbors. Use
        Discrete(range(lower, upper + 1)) for an integer variable: a range isn't copied, so it can have up to
        sys.maxsize values. A list is stored as a tuple.

        Random selection draws a value uniformly. Pitch adjustment moves the value by 1 to mpai positions (with mpai =
        1, to a neighboring value, as in the original paper). A fair coin picks the direction, except that the first and
        last values always move inward. The value only stays the same when mpai is 0 or there is a single value.

        For unordered categories (for example, colors), neighbors are simply whichever values are next to each other in
        the list, so pitch adjustment is an arbitrary nearby move.
    """

    values: tuple[Hashable, ...] | range
    _positions: dict[Hashable, int] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        values = self.values
        # a set's order is arbitrary (for strings, it changes between interpreter runs), so it can't define neighbors
        if isinstance(values, str | bytes | set | frozenset) or not isinstance(values, Iterable):
            raise TypeError(f'values must be a sequence of values or a range, not {type(values).__name__}')
        if isinstance(values, range):
            positions = None  # range.index() is O(1) for ints, so no dict is needed
            try:
                len(values)
            except OverflowError:
                raise ValueError(f'a range must have at most sys.maxsize values, got {values!r}') from None
        else:
            values = tuple(values)
            object.__setattr__(self, 'values', values)
            positions = {value: i for i, value in enumerate(values)}  # raises TypeError for unhashable values
            # dict keys collapse values that compare equal (0, False, and 0.0; or 0.0 and -0.0), so this catches those
            if len(positions) != len(values):
                raise ValueError('values must be unique')
            if any(value != value for value in values):
                raise ValueError('values must not contain NaN')
        if not values:
            raise ValueError('values must not be empty')
        object.__setattr__(self, '_positions', positions)

    def _index(self, value: Any) -> int:
        if self._positions is None:
            # operator.index() rejects floats, for which range.index() is a slow linear scan
            return self.values.index(operator.index(value))
        return self._positions[value]

    def _sample(self, rng: Random) -> Any:
        return self.values[rng.randrange(len(self.values))]

    def _adjust(self, value: Any, rng: Random, settings: Any) -> Any:
        # How many positions the value can move down and up, at most mpai, without leaving the list. If it can move both
        # ways, a fair coin picks; at either end, it moves inward. The draws match 1.x, so seeded searches reproduce it.
        index = self._index(value)
        max_down = min(settings.mpai, index)
        max_up = min(settings.mpai, len(self.values) - index - 1)
        if max_down > 0 and (max_up <= 0 or rng.random() < 0.5):
            return self.values[index - rng.randint(1, max_down)]
        if max_up > 0:
            return self.values[index + rng.randint(1, max_up)]
        return value

    def _check(self, value: Any) -> Any:
        try:
            return self.values[self._index(value)]  # the stored value, so 1.0 becomes 1 if 1 is the value
        except (KeyError, TypeError, ValueError):
            raise ValueError(f'{value!r} is not one of the values') from None


@dataclass(frozen=True, slots=True)
class Fixed:

    """
        A variable held at one value. It's never sampled or adjusted, and draws no random numbers. Use an immutable
        value (for example, a number, string, or tuple), since every harmony shares it.
    """

    value: Any

    def _sample(self, rng: Random) -> Any:
        return self.value

    def _check(self, value: Any) -> Any:
        if value is not self.value and value != self.value:  # the identity check accepts Fixed(nan)'s own nan
            raise ValueError(f'{value!r} does not equal the fixed value {self.value!r}')
        return self.value


Variable = Continuous | Discrete | Fixed
