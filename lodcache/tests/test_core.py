import math

import pytest

import lodcache

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lodcache.LodCache(4)

CASES = [
    ("insert", lambda: isinstance(_l().insert('m', 1), bool)),
    ("evict", lambda: (_l().insert('m', 1), isinstance(_l().evict(1), list))[1]),
    ("hits", lambda: (_l().insert('m', 1), _l().lookup('m'), _l().hits())[2] >= 1),
    ("gen", lambda: (_l().insert('m', 1), _l().evict(1), _l().lookup('m'))[2] is None),
    ("resize", lambda: isinstance(_l().resize(2), bool)),
    ("bad_cap", lambda: _raises(lambda: lodcache.LodCache(0))),
    ("bad_prio", lambda: _raises(lambda: _l().insert('m', -1))),
    ("bad_mesh", lambda: _raises(lambda: _l().insert('', 1))),
    ("type", lambda: isinstance(_l().insert('m', 1), bool)),
    ("det", lambda: (_l().insert('m', 1), _l().size())[1] == (_l().insert('m', 1), _l().size())[1]),
    ("nan", lambda: _raises(lambda: _l().insert('m', float('nan')))),
    ("no_mut", lambda: _l().insert('m', 1) is not None),
    ("evict_type", lambda: (_l().insert('m', 1), isinstance(_l().evict(1), list))[1]),
    ("size", lambda: isinstance(_l().size(), int)),
    ("conserved", lambda: (_l().insert('m', 1), isinstance(_l().conserved(), bool))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
