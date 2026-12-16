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

from .search import Harmony, Result, Run, harmony_search
from .variables import Continuous, Discrete, Fixed

__all__ = ['Continuous', 'Discrete', 'Fixed', 'Harmony', 'Result', 'Run', 'harmony_search']

_REMOVED = {'ObjectiveFunctionInterface', 'HarmonySearch', 'harmony_search_serial', 'HarmonySearchResults'}


def __getattr__(name):
    if name in _REMOVED:
        raise ImportError(f'{name} was removed in pyHarmonySearch 2.0. Pass a fitness function and a list of variables '
                          'to harmony_search() instead; see "Migrating from 1.x" in the README '
                          '(https://github.com/lanl/pyHarmonySearch#migrating-from-1x), or pin pyharmonysearch<2.',
                          name=name, path=__file__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
