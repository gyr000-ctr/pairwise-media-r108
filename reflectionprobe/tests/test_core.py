import math

import pytest

import reflectionprobe

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _r():
    return reflectionprobe.ReflectionProbe((0.0, 0.0, 0.0), ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)), 2.0)

CASES = [
    ("reflect", lambda: len(_r().reflect((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))) == 3),
    ("unit", lambda: abs(math.sqrt(sum(c * c for c in _r().reflect((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)))) - 1.0) < 1e-9),
    ("weights", lambda: isinstance(_r().blend_weights((0.5, 0.5, 0.5)), dict)),
    ("sum", lambda: abs(sum(_r().blend_weights((0.5, 0.5, 0.5)).values()) - 1.0) < 1e-12),
    ("outside", lambda: abs(sum(_r().blend_weights((9.0, 9.0, 9.0)).values())) < 1e-12),
    ("bad_blend", lambda: _raises(lambda: reflectionprobe.ReflectionProbe((0.0, 0.0, 0.0), ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)), 0.0))),
    ("bad_pos", lambda: _raises(lambda: reflectionprobe.ReflectionProbe((0.0, 0.0), ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)), 2.0))),
    ("bad_box", lambda: _raises(lambda: reflectionprobe.ReflectionProbe((0.0, 0.0, 0.0), ((1.0, 1.0), (-1.0, -1.0)), 2.0))),
    ("type", lambda: isinstance(_r().reflect((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)), tuple)),
    ("det", lambda: _r().reflect((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)) == _r().reflect((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0))),
    ("nan", lambda: _raises(lambda: _r().reflect((float('nan'), 0.0, 0.0), (-1.0, 0.0, 0.0)))),
    ("no_mut", lambda: _r().blend_weights((0.1, 0.1, 0.1)) is not None),
    ("w_type", lambda: isinstance(_r().blend_weights((0.1, 0.1, 0.1)), dict)),
    ("parallax", lambda: isinstance(_r().parallax((1.0, 1.0, 1.0), (1.0, 0.0, 0.0)), tuple)),
    ("float", lambda: isinstance(_r().reflect((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
