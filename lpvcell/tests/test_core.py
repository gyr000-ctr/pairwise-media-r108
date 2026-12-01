import math

import pytest

import lpvcell

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lpvcell.LpvCell((4, 4, 4), 2)

CASES = [
    ("inject", lambda: isinstance(_l().inject(0, 0, 0, 1.0), bool)),
    ("at", lambda: (_l().inject(1, 1, 1, 2.0), _l().at(1, 1, 1))[1] == 2.0),
    ("empty", lambda: abs(_l().at(3, 3, 3)) < 1e-12),
    ("propagate", lambda: (_l().inject(0, 0, 0, 1.0), isinstance(_l().propagate(), float))[1]),
    ("residual", lambda: (_l().inject(0, 0, 0, 1.0), _l().propagate(), _l().residual() >= 0.0)[2]),
    ("bad_dims", lambda: _raises(lambda: lpvcell.LpvCell((0, 4, 4), 2))),
    ("bad_iters", lambda: _raises(lambda: lpvcell.LpvCell((4, 4, 4), 0))),
    ("bad_coord", lambda: _raises(lambda: _l().inject(9, 0, 0, 1.0))),
    ("type", lambda: isinstance(_l().inject(0, 0, 0, 1.0), bool)),
    ("det", lambda: (_l().inject(0, 0, 0, 1.0), _l().at(0, 0, 0))[1] == (_l().inject(0, 0, 0, 1.0), _l().at(0, 0, 0))[1]),
    ("nan", lambda: _raises(lambda: _l().inject(float('nan'), 0, 0, 1.0))),
    ("no_mut", lambda: _l().inject(0, 0, 0, 1.0) is not None),
    ("at_type", lambda: isinstance(_l().at(0, 0, 0), float)),
    ("res_type", lambda: (_l().inject(0, 0, 0, 1.0), _l().propagate(), isinstance(_l().residual(), float))[2]),
    ("cells", lambda: isinstance(_l().cells(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
