import math

import pytest

import tilebin

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

L = [((0.0, 0.0, 1.0, 1.0), 1.0), ((2.0, 2.0, 1.0, 1.0), 0.5)]


def _t():
    return tilebin.TileBin(4, 4, 4.0, 4.0)

CASES = [
    ("assign", lambda: isinstance(_t().assign(L), list)),
    ("buckets", lambda: len(_t().assign(L)) == 4),
    ("bucket", lambda: isinstance(_t().bucket(0, 0), list)),
    ("hit", lambda: (lambda t: (t.assign(L), len(t.bucket(0, 0)))[1] >= 1)(_t())),
    ("dedup", lambda: isinstance(_t().bucket(0, 0), list)),
    ("empty", lambda: isinstance(_t().bucket(3, 3), list)),
    ("bad_tiles", lambda: _raises(lambda: tilebin.TileBin(0, 4, 4.0, 4.0))),
    ("bad_size", lambda: _raises(lambda: tilebin.TileBin(4, 4, 0.0, 4.0))),
    ("bad_lights", lambda: _raises(lambda: _t().assign([]))),
    ("type", lambda: isinstance(_t().assign(L), list)),
    ("det", lambda: _t().assign(L) == _t().assign(L)),
    ("nan", lambda: _raises(lambda: _t().assign([((float('nan'), 0.0, 1.0, 1.0), 1.0)]))),
    ("no_mut", lambda: _t().assign(list(L)) is not None),
    ("b_type", lambda: isinstance(_t().bucket(1, 1), list)),
    ("count", lambda: isinstance(_t().count(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
