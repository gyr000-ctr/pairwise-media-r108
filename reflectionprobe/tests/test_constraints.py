"""题面硬约束的独立校验测试（仅标准库 + pytest）。

与 tests/test_core.py 的冒烟用例互补：这里用与实现无关的第二条计算路径
（手写反射公式、六面平面求交暴力枚举、独立距离权重公式）核对
reflectionprobe 的数值契约，并覆盖退化盒、硬切换、可区分报错与性能预算。

运行：cd reflectionprobe && python -m pytest tests -q
"""

import math
import random
import time

import pytest

import reflectionprobe
from reflectionprobe import (
    BlendWeights,
    InvalidBlendRadiusError,
    InvalidDirectionError,
    InvalidProbeBoxError,
    InvalidProbePositionError,
    InvalidQueryPointError,
    ReflectionProbe,
)

TOL_DIR = 1e-9
TOL_HIT = 1e-9
TOL_SUM = 1e-12


# ---------------------------------------------------------------------------
# 与实现无关的参照路径
# ---------------------------------------------------------------------------
def oracle_normalize(v):
    length = math.hypot(v[0], v[1], v[2])
    return v[0] / length, v[1] / length, v[2] / length


def oracle_reflect(n, v):
    """独立的 GLSL reflect(I, N) 解析参照（不调用包内任何反射代码）。"""
    nn = oracle_normalize(n)
    dot = nn[0] * v[0] + nn[1] * v[1] + nn[2] * v[2]
    r = (
        v[0] - 2.0 * dot * nn[0],
        v[1] - 2.0 * dot * nn[1],
        v[2] - 2.0 * dot * nn[2],
    )
    return oracle_normalize(r)


def oracle_apply_matrix(m, v):
    return oracle_normalize(
        (
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        )
    )


def oracle_ray_box_face_hits(p, d, lo, hi):
    """六面平面求交的暴力参照：枚举 6 个盒面，保留落在面内的前向最近命中。

    与 slab 实现不同的代码路径：直接解每个平面的 t，再检查另外两个坐标是否
    落在盒区间内。返回命中点；无命中返回 None。
    """
    dd = oracle_normalize(d)
    hits = []
    for axis in range(3):
        for bound in (lo[axis], hi[axis]):
            if dd[axis] == 0.0:
                continue
            t = (bound - p[axis]) / dd[axis]
            point = (
                p[0] + t * dd[0],
                p[1] + t * dd[1],
                p[2] + t * dd[2],
            )
            on_face = all(
                lo[i] - 1e-9 <= point[i] <= hi[i] + 1e-9 for i in range(3)
            )
            if on_face and math.isfinite(t):
                hits.append((t, point))
    forward = [item for item in hits if item[0] >= -1e-9]
    if not forward:
        return None
    return min(forward, key=lambda item: item[0])[1]


def oracle_weights(probes, p):
    """独立的距离衰减 + 归一化权重参照，返回按探针顺序的权重列表。"""
    raw = []
    for probe in probes:
        distance = math.hypot(
            p[0] - probe.pos[0], p[1] - probe.pos[1], p[2] - probe.pos[2]
        )
        if distance >= probe.blend:
            raw.append(0.0)
        else:
            raw.append(1.0 - distance / probe.blend)
    active_total = math.fsum(w for w in raw if w > 0.0)
    if active_total <= 0.0:
        return [0.0] * len(probes)
    return [w / active_total if w > 0.0 else 0.0 for w in raw]


def make_probe(pos=(0.0, 0.0, 0.0), box=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
               blend=2.0, orientation=None):
    return ReflectionProbe(pos, box, blend, orientation)


# ---------------------------------------------------------------------------
# 1. 反射方向：解析公式 + 探针朝向，误差 <= 1e-9
# ---------------------------------------------------------------------------
KNOWN_REFLECT_CASES = [
    ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
    ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    ((0.0, 1.0, 0.0), (1.0, -1.0, 0.0),
     (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0)),
]


@pytest.mark.parametrize("n,v,expected", KNOWN_REFLECT_CASES)
def test_reflect_known_analytic(n, v, expected):
    got = make_probe().reflect(n, v)
    assert isinstance(got, tuple)
    assert all(isinstance(c, float) for c in got)
    assert max(abs(a - b) for a, b in zip(got, expected)) <= TOL_DIR
    assert abs(math.sqrt(sum(c * c for c in got)) - 1.0) <= TOL_DIR


def test_reflect_matches_independent_oracle_random():
    rng = random.Random(63979)
    for _ in range(500):
        n = tuple(rng.uniform(-2.0, 2.0) for _ in range(3))
        v = tuple(rng.uniform(-3.0, 3.0) for _ in range(3))
        if math.hypot(*n) == 0.0 or math.hypot(*v) == 0.0:
            continue
        got = make_probe().reflect(n, v)
        expected = oracle_reflect(n, v)
        assert math.dist(got, expected) <= TOL_DIR
        assert abs(math.sqrt(sum(c * c for c in got)) - 1.0) <= 1e-12


def test_reflect_non_unit_inputs_same_direction():
    base = make_probe().reflect((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
    scaled = make_probe().reflect((0.0, 5.0, 0.0), (0.0, -7.0, 0.0))
    assert math.dist(base, scaled) <= TOL_DIR


def test_reflect_deterministic():
    probe = make_probe()
    args = ((0.3, 0.9, -0.2), (-0.4, -0.6, 0.7))
    assert probe.reflect(*args) == probe.reflect(*args)


ROT_Z_90 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
# 该矩阵把 +X 旋到 +Y、+Y 旋到 -X（行主序 M @ v）。


def test_reflect_with_orientation_matches_oracle():
    probe = make_probe(orientation=ROT_Z_90)
    for n, v, _expected in KNOWN_REFLECT_CASES[:3]:
        raw = oracle_reflect(n, v)
        expected = oracle_apply_matrix(ROT_Z_90, raw)
        got = probe.reflect(n, v)
        assert math.dist(got, expected) <= TOL_DIR


def test_reflect_identity_orientation_matches_default():
    probe_id = make_probe(
        orientation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    probe_def = make_probe()
    n = (0.2, 0.8, 0.5)
    v = (-0.3, -0.5, 0.8)
    assert math.dist(probe_id.reflect(n, v), probe_def.reflect(n, v)) <= 1e-12


def test_reflect_module_function_forms():
    n = (0.0, 1.0, 0.0)
    v = (0.0, -1.0, 0.0)
    assert reflectionprobe.reflect(n, v) == make_probe().reflect(n, v)
    probe = make_probe(orientation=ROT_Z_90)
    assert reflectionprobe.reflect(probe, n, v) == probe.reflect(n, v)


@pytest.mark.parametrize(
    "n,v",
    [
        ((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
        ((float("nan"), 0.0, 0.0), (-1.0, 0.0, 0.0)),
        ((0.0, float("inf"), 0.0), (-1.0, 0.0, 0.0)),
        ((0.0, 1.0), (0.0, -1.0, 0.0)),
        ("up", (0.0, -1.0, 0.0)),
    ],
)
def test_reflect_invalid_directions_raise(n, v):
    with pytest.raises(ValueError):
        make_probe().reflect(n, v)
    with pytest.raises(InvalidDirectionError):
        make_probe().reflect(n, v)


# ---------------------------------------------------------------------------
# 2. 视差校正：包围盒求交命中点与独立解析 / 暴力求交 <= 1e-9
# ---------------------------------------------------------------------------
ANALYTIC_PARALLAX_CASES = [
    # 演示脚本同款：盒 [-1,1]^3，从 (2,0,0) 沿 -X 射入，命中 x=1。
    ((2.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-1.0, -1.0, -1.0),
     (1.0, 1.0, 1.0), (1.0, 0.0, 0.0)),
    # 盒内沿 +Y 出发，离开点 y=1。
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, -1.0, -1.0),
     (1.0, 1.0, 1.0), (0.0, 1.0, 0.0)),
    # 盒内沿 -Z 出发，离开点 z=-3（非对称盒）。
    ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-2.0, -1.0, -3.0),
     (2.0, 1.0, 3.0), (0.0, 0.0, -3.0)),
    # 非轴对齐方向的解析解：盒 [-2,2]^3，p=(4,0,0)，d=(-1,0,0) → x=2。
    ((4.0, 0.5, -0.5), (-1.0, 0.0, 0.0), (-2.0, -2.0, -2.0),
     (2.0, 2.0, 2.0), (2.0, 0.5, -0.5)),
]


@pytest.mark.parametrize("p,d,lo,hi,expected", ANALYTIC_PARALLAX_CASES)
def test_parallax_analytic_hits(p, d, lo, hi, expected):
    probe = ReflectionProbe((0.0, 0.0, 0.0), (hi, lo), 2.0)
    hit = probe.parallax(p, d)
    assert math.dist(hit, expected) <= TOL_HIT
    # 命中点必须真的落在盒面上（至少一个坐标等于边界）。
    on_surface = any(
        abs(hit[a] - lo[a]) <= 1e-9 or abs(hit[a] - hi[a]) <= 1e-9
        for a in range(3)
    )
    assert on_surface


def test_parallax_reversed_corners_same_hit():
    p, d = (2.0, 0.0, 0.0), (-1.0, 0.0, 0.0)
    a = ReflectionProbe((0, 0, 0), ((-1, -1, -1), (1, 1, 1)), 2.0)
    b = ReflectionProbe((0, 0, 0), ((1, 1, 1), (-1, -1, -1)), 2.0)
    assert a.parallax(p, d) == b.parallax(p, d)


def test_parallax_matches_face_bruteforce_random():
    rng = random.Random(63980)
    for case in range(400):
        lo = tuple(rng.uniform(-4.0, -0.5) for _ in range(3))
        hi = tuple(rng.uniform(0.5, 4.0) for _ in range(3))
        # 一半起点在盒内，一半在盒外（带明显余量，避开边界歧义）。
        if case % 2 == 0:
            p = tuple(rng.uniform(lo[a] + 0.2, hi[a] - 0.2) for a in range(3))
        else:
            axis = rng.randrange(3)
            p = [rng.uniform(-2.0, 2.0) for _ in range(3)]
            p[axis] = (hi[axis] + rng.uniform(0.5, 3.0)) if case % 4 else (
                lo[axis] - rng.uniform(0.5, 3.0)
            )
            p = tuple(p)
        d = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        if math.hypot(*d) < 1e-6:
            continue
        probe = ReflectionProbe((0, 0, 0), (lo, hi), 10.0)
        got = probe.parallax(p, d)
        expected_hit = oracle_ray_box_face_hits(p, d, lo, hi)
        expected = expected_hit if expected_hit is not None else tuple(float(c) for c in p)
        assert math.dist(got, expected) <= TOL_HIT, (p, d, lo, hi, got, expected)


def test_parallax_parallel_miss_returns_origin():
    # 方向沿 Y，起点 X=2 在盒 [-1,1] 外且方向与 X slab 平行 → 错过。
    probe = make_probe()
    p = (2.0, 0.0, 0.0)
    assert probe.parallax(p, (0.0, 1.0, 0.0)) == p


def test_parallax_returns_tuple_floats():
    hit = make_probe().parallax((1.0, 1.0, 1.0), (1.0, 0.0, 0.0))
    assert isinstance(hit, tuple) and len(hit) == 3
    assert all(isinstance(c, float) for c in hit)


def test_parallax_direction_uses_hit_to_probe():
    # 盒 [-1,1]^3、探针在原点；p=(2,0,0) 沿 -X 命中 H=(1,0,0)；
    # 校正方向 normalize(H - C) = +X。
    probe = make_probe()
    corrected = probe.parallax_direction((2.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
    assert math.dist(corrected, (1.0, 0.0, 0.0)) <= TOL_DIR
    assert abs(math.sqrt(sum(c * c for c in corrected)) - 1.0) <= TOL_DIR


def test_sample_end_to_end_matches_independent_pipeline():
    probe = make_probe()
    # p=(2,0,0) 在盒外；令反射方向恰为 -X（n=v=+X 时解析反射为 -X），
    # 射线命中 H=(1,0,0)，校正方向为 normalize(H - C) = +X。
    p = (2.0, 0.0, 0.0)
    n = (1.0, 0.0, 0.0)
    v = (1.0, 0.0, 0.0)
    got = probe.sample(p, n, v)
    r = oracle_reflect(n, v)
    assert math.dist(r, (-1.0, 0.0, 0.0)) <= TOL_DIR
    hit = oracle_ray_box_face_hits(p, r, probe.box_min, probe.box_max)
    assert math.dist(hit, (1.0, 0.0, 0.0)) <= TOL_HIT
    expected = oracle_normalize(
        (hit[0] - probe.pos[0], hit[1] - probe.pos[1], hit[2] - probe.pos[2])
    )
    assert math.dist(got, expected) <= TOL_DIR
    assert math.dist(got, (1.0, 0.0, 0.0)) <= TOL_DIR

    # 反射方向与盒平行错过时，sample 退化为反射方向本身。
    got_miss = probe.sample(p, (0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
    assert math.dist(got_miss, (0.0, 1.0, 0.0)) <= TOL_DIR


# ---------------------------------------------------------------------------
# 3. 退化包围盒（零体积）：不参与视差，但仍可采样与混合
# ---------------------------------------------------------------------------
DEGENERATE_BOXES = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),       # 零维点
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),       # 沿 X 的线段（Y/Z 厚度 0）
    ((-1.0, -1.0, 0.0), (1.0, 1.0, 0.0)),     # XY 平面（Z 厚度 0）
]


@pytest.mark.parametrize("a,b", DEGENERATE_BOXES)
def test_degenerate_box_skips_parallax_but_samples(a, b):
    probe = ReflectionProbe((0.0, 0.0, 0.0), (a, b), 1.0)
    assert probe.is_degenerate is True
    assert probe.volume == 0.0
    p = (0.5, 0.5, 0.5)
    d = (1.0, 0.0, 0.0)
    assert probe.parallax(p, d) == (float(p[0]), float(p[1]), float(p[2]))
    direction = probe.reflect((0.0, 0.0, 1.0), (0.0, 0.0, -1.0))
    assert math.dist(direction, oracle_reflect((0, 0, 1), (0, 0, -1))) <= TOL_DIR
    weights = probe.blend_weights((0.2, 0.2, 0.2))
    assert isinstance(weights, dict)
    assert abs(sum(weights.values()) - 1.0) <= TOL_SUM


def test_degenerate_box_constructible_with_reversed_corners():
    probe = ReflectionProbe((0, 0, 0), ((1, 1, 0), (-1, -1, 0)), 1.0)
    assert probe.is_degenerate is True
    assert probe.parallax((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)) == (0.0, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. 两探针距离权重混合：和为 1、半径外硬切换、调用约定与返回形态
# ---------------------------------------------------------------------------
def test_single_probe_inside_weights_sum_one():
    probe = make_probe()
    weights = probe.blend_weights((0.5, 0.5, 0.5))
    assert isinstance(weights, BlendWeights)
    assert len(weights) == 1
    assert abs(sum(weights.values()) - 1.0) <= TOL_SUM
    assert abs(weights[probe] - 1.0) <= TOL_SUM
    assert weights.weights == [pytest.approx(1.0, abs=TOL_SUM)]


def test_single_probe_far_outside_hard_switch():
    probe = make_probe()
    weights = probe.blend_weights((9.0, 9.0, 9.0))
    assert sum(weights.values()) == 0.0
    assert weights[probe] == 0.0  # 精确零，无残留


def test_two_probes_symmetric_equal_weights():
    a = make_probe(pos=(0.0, 0.0, 0.0))
    b = make_probe(pos=(1.0, 0.0, 0.0))
    point = (0.5, 0.0, 0.0)
    weights = a.blend_weights(b, point)
    assert isinstance(weights, dict)
    assert len(weights) == 2
    assert abs(sum(weights.values()) - 1.0) <= TOL_SUM
    assert abs(weights[a] - 0.5) <= TOL_SUM
    assert abs(weights[b] - 0.5) <= TOL_SUM
    assert weights[0] == pytest.approx(0.5, abs=TOL_SUM)
    assert weights[1] == pytest.approx(0.5, abs=TOL_SUM)
    assert weights.weights == [pytest.approx(0.5, abs=TOL_SUM),
                               pytest.approx(0.5, abs=TOL_SUM)]
    assert weights.probes == (a, b)


def test_two_probes_asymmetric_matches_independent_oracle():
    a = ReflectionProbe((0.0, 0.0, 0.0), ((-1, -1, -1), (1, 1, 1)), 4.0)
    b = ReflectionProbe((3.0, 1.0, 0.0), ((-1, -1, -1), (1, 1, 1)), 2.0)
    rng = random.Random(63981)
    for _ in range(200):
        point = tuple(rng.uniform(-2.0, 4.0) for _ in range(3))
        weights = a.blend_weights(b, point)
        expected = oracle_weights([a, b], point)
        if sum(expected) > 0.0:
            assert abs(sum(weights.values()) - 1.0) <= TOL_SUM
        else:
            assert sum(weights.values()) == 0.0
        for probe, expected_w in zip((a, b), expected):
            assert abs(weights[probe] - expected_w) <= 1e-10
        assert weights.weights == [
            pytest.approx(w, abs=1e-10) for w in expected
        ]


def test_closer_probe_gets_larger_weight():
    a = make_probe(pos=(0.0, 0.0, 0.0), blend=10.0)
    b = make_probe(pos=(5.0, 0.0, 0.0), blend=10.0)
    weights = a.blend_weights(b, (1.0, 0.0, 0.0))
    assert weights[a] > weights[b]
    assert weights[a] + weights[b] == pytest.approx(1.0, abs=TOL_SUM)


def test_hard_switch_at_exact_radius_and_beyond():
    a = make_probe(pos=(0.0, 0.0, 0.0), blend=2.0)
    b = make_probe(pos=(4.0, 0.0, 0.0), blend=2.0)
    # 查询点 (2,0,0)：恰在 a 的半径边界（d == R → 0），距 b 为 2 也在边界。
    weights = a.blend_weights(b, (2.0, 0.0, 0.0))
    assert weights[a] == 0.0
    assert weights[b] == 0.0
    assert sum(weights.values()) == 0.0
    # 远离两个探针（Y 方向拉开）时同样硬切换，且不产生负权重。
    far = a.blend_weights(b, (2.0, 5.0, 0.0))
    assert all(value == 0.0 for value in far.values())
    assert all(value >= 0.0 for value in far.values())


def test_mixed_inside_outside_no_residual():
    a = make_probe(pos=(0.0, 0.0, 0.0), blend=2.0)
    b = make_probe(pos=(10.0, 0.0, 0.0), blend=2.0)
    weights = a.blend_weights(b, (0.0, 0.0, 0.0))
    assert abs(weights[a] - 1.0) <= TOL_SUM
    assert weights[b] == 0.0
    assert abs(sum(weights.values()) - 1.0) <= TOL_SUM


def test_blend_call_conventions_equivalent():
    a = make_probe(pos=(0, 0, 0))
    b = make_probe(pos=(1, 0, 0))
    p = (0.5, 0.0, 0.0)
    via_method_order1 = a.blend_weights(b, p)
    via_method_order2 = a.blend_weights(p, b)
    via_module_args = reflectionprobe.blend_weights(a, b, p)
    via_module_list = reflectionprobe.blend_weights([a, b], p)
    via_module_tuple = reflectionprobe.blend_weights((a, b), p)
    for weights in (via_method_order2, via_module_args, via_module_list,
                    via_module_tuple):
        assert abs(weights[a] - via_method_order1[a]) <= 1e-15
        assert abs(weights[b] - via_method_order1[b]) <= 1e-15


def test_blend_requires_point():
    with pytest.raises(ValueError):
        make_probe().blend_weights()
    with pytest.raises(InvalidQueryPointError):
        reflectionprobe.blend_weights([make_probe()])


# ---------------------------------------------------------------------------
# 5. 非法参数：位置与混合半径可区分报错
# ---------------------------------------------------------------------------
def test_bad_position_and_bad_blend_are_distinct_types():
    box = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    with pytest.raises(InvalidProbePositionError) as pos_info:
        ReflectionProbe((0.0, 0.0), box, 2.0)
    with pytest.raises(InvalidBlendRadiusError) as blend_info:
        ReflectionProbe((0.0, 0.0, 0.0), box, 0.0)
    assert type(pos_info.value) is not type(blend_info.value)
    assert issubclass(InvalidProbePositionError, ValueError)
    assert issubclass(InvalidBlendRadiusError, ValueError)
    # 两者都能被题面默认的 ValueError 捕获。
    assert isinstance(pos_info.value, ValueError) and isinstance(
        blend_info.value, ValueError
    )


@pytest.mark.parametrize(
    "bad_pos",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        ("0", "0", "0"),
        None,
        42,
    ],
)
def test_invalid_positions_raise_position_error(bad_pos):
    with pytest.raises(InvalidProbePositionError):
        ReflectionProbe(bad_pos, ((-1, -1, -1), (1, 1, 1)), 2.0)


@pytest.mark.parametrize("bad_blend", [0.0, -1.0, -0.5, float("nan"),
                                      float("inf"), "-2", "2", None, True])
def test_invalid_blend_radii_raise_blend_error(bad_blend):
    with pytest.raises(InvalidBlendRadiusError):
        ReflectionProbe((0.0, 0.0, 0.0), ((-1, -1, -1), (1, 1, 1)), bad_blend)


@pytest.mark.parametrize(
    "bad_box",
    [
        ((1.0, 1.0), (-1.0, -1.0)),
        ((1.0, 1.0, 1.0),),
        ((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0)),
        "not-a-box",
    ],
)
def test_invalid_boxes_raise_box_error(bad_box):
    with pytest.raises(InvalidProbeBoxError):
        ReflectionProbe((0.0, 0.0, 0.0), bad_box, 2.0)


def test_package_exports_contract_names():
    for name in (
        "ReflectionProbe",
        "InvalidProbePositionError",
        "InvalidProbeBoxError",
        "InvalidBlendRadiusError",
        "InvalidDirectionError",
        "InvalidQueryPointError",
        "BlendWeights",
        "reflect",
        "parallax",
        "blend_weights",
        "cube_face_index",
        "cube_uv",
    ):
        assert hasattr(reflectionprobe, name), name


# ---------------------------------------------------------------------------
# 6. 立方体贴图方向映射的基本性质
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "direction,face",
    [
        ((1.0, 0.0, 0.0), 0),
        ((-1.0, 0.0, 0.0), 1),
        ((0.0, 1.0, 0.0), 2),
        ((0.0, -1.0, 0.0), 3),
        ((0.0, 0.0, 1.0), 4),
        ((0.0, 0.0, -1.0), 5),
    ],
)
def test_cube_face_selection(direction, face):
    assert reflectionprobe.cube_face_index(direction) == face
    got_face, u, v = reflectionprobe.cube_uv(direction)
    assert got_face == face
    assert -1.0 - 1e-12 <= u <= 1.0 + 1e-12
    assert -1.0 - 1e-12 <= v <= 1.0 + 1e-12


def test_cube_uv_random_inside_range():
    rng = random.Random(63982)
    for _ in range(300):
        d = oracle_normalize(tuple(rng.uniform(-1, 1) for _ in range(3)))
        _, u, v = reflectionprobe.cube_uv(d)
        assert -1.0 - 1e-9 <= u <= 1.0 + 1e-9
        assert -1.0 - 1e-9 <= v <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# 7. 性能：1 万次完整查询（反射 + 视差 + 双探针混合）<= 500 ms
# ---------------------------------------------------------------------------
def test_10000_queries_within_500ms():
    a = ReflectionProbe((0.0, 0.0, 0.0), ((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0)), 5.0)
    b = ReflectionProbe((3.0, 0.0, 0.0), ((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0)), 5.0)
    rng = random.Random(63983)
    points = [
        (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5))
        for _ in range(10000)
    ]
    normals = [oracle_normalize((rng.uniform(-1, 1), rng.uniform(-1, 1),
                                 rng.uniform(-1, 1))) for _ in range(256)]
    views = [oracle_normalize((rng.uniform(-1, 1), rng.uniform(-1, 1),
                               rng.uniform(-1, 1))) for _ in range(256)]

    # 预热（含首次导入 / 分支预测等无关因素）。
    a.reflect(normals[0], views[0])
    a.parallax(points[0], views[0])
    a.blend_weights(b, points[0])

    started = time.perf_counter()
    sink = 0.0
    for i in range(10000):
        n = normals[i & 255]
        v = views[i & 255]
        direction = a.reflect(n, v)
        hit = a.parallax(points[i], direction)
        weights = a.blend_weights(b, points[i])
        sink += hit[0] + weights[a] + weights[b]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print("\n10000 full queries elapsed: %.1f ms (sink=%r)" % (elapsed_ms, sink))
    assert elapsed_ms <= 500.0, "10000 queries took %.1f ms > 500 ms" % elapsed_ms
