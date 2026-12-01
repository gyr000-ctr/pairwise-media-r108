import math

import pytest

import occluderfuse

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
B = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]


def _o():
    return occluderfuse.OccluderFuse()

CASES = [
    ("add", lambda: isinstance(_o().add(A), bool)),
    ("outline", lambda: (_o().add(A), isinstance(_o().outline(), list))[1]),
    ("segments", lambda: (_o().add(A), _o().segments() == 4)[1]),
    ("contained", lambda: (_o().add(A), _o().add([(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)]), _o().segments() == 4)[2]),
    ("closed", lambda: isinstance(_o().closed(), bool)),
    ("bad_poly", lambda: _raises(lambda: _o().add([(0.0, 0.0), (1.0, 1.0)]))),
    ("bad_self", lambda: _raises(lambda: _o().add([(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)]))),
    ("bad_point", lambda: _raises(lambda: _o().add([(0.0, 0.0), (1.0,), (1.0, 1.0)]))),
    ("type", lambda: isinstance(_o().add(A), bool)),
    ("det", lambda: (_o().add(A), _o().segments())[1] == (_o().add(A), _o().segments())[1]),
    ("nan", lambda: _raises(lambda: _o().add([(float('nan'), 0.0), (1.0, 0.0), (1.0, 1.0)]))),
    ("no_mut", lambda: _o().add(list(A)) is not None),
    ("out_type", lambda: isinstance(_o().outline(), list)),
    ("seg_type", lambda: isinstance(_o().segments(), int)),
    ("count", lambda: isinstance(_o().count(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
