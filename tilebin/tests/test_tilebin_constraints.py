"""tilebin 题面硬约束的可复跑验证。

包含一条与实现无关的逐块暴力相交预言机（独立编写、直接按块枚举），
覆盖：

- 每块光源集合与暴力结果逐项一致（随机 + 边界偏向用例，精确相等）；
- 块边界 / 角点 / 相切光源不漏选、不跨块重复计数；
- 光源跨多块时同一块内索引去重；
- 空块（含 assign 之前）返回空列表而不是 None；
- 确定性、重复 assign 替换、入参不被修改；
- 非法块尺寸与非法光源半径抛出可区分的异常类型（均为 ValueError）；
- 1 万光源 × 64 块的 assign 耗时不超过 500 ms。

仅依赖标准库与 pytest（pytest 是题目自带测试已使用的框架）。
"""

import math
import random
import time

import pytest

import tilebin
from tilebin import (
    InvalidLightError,
    InvalidLightRadiusError,
    InvalidTileSizeError,
    TileBin,
    TileBinError,
)


# ---------------------------------------------------------------------------
# 独立暴力预言机：不调用 TileBin，直接对每个块 × 每个光源做圆-AABB 相交。
# 表形状与 TileBin.assign 一致：table[i][j]，i 为 x 列、j 为 y 行。
# ---------------------------------------------------------------------------

def brute_table(tiles_x, tiles_y, w, h, lights):
    tile_w = w / tiles_x
    tile_h = h / tiles_y
    table = [[[] for _ in range(tiles_y)] for _ in range(tiles_x)]
    for i in range(tiles_x):
        x0 = i * tile_w
        x1 = (i + 1) * tile_w
        for j in range(tiles_y):
            y0 = j * tile_h
            y1 = (j + 1) * tile_h
            for index, light in enumerate(lights):
                shape, radius = light
                cx, cy = shape[0], shape[1]
                dx = max(x0 - cx, 0.0, cx - x1)
                dy = max(y0 - cy, 0.0, cy - y1)
                if dx * dx + dy * dy <= radius * radius:
                    table[i][j].append(index)
    return table


def assert_matches_brute(bin_obj, lights):
    expected = brute_table(
        bin_obj.tiles_x, bin_obj.tiles_y, bin_obj.width, bin_obj.height, lights
    )
    actual = bin_obj.assign(lights)
    # assign 的返回值与 bucket() 访问的是同一张表。
    assert isinstance(actual, list)
    assert len(actual) == bin_obj.tiles_x
    for i in range(bin_obj.tiles_x):
        assert len(actual[i]) == bin_obj.tiles_y
        for j in range(bin_obj.tiles_y):
            got = bin_obj.bucket(i, j)
            want = expected[i][j]
            assert isinstance(got, list)
            # 逐项一致：顺序（光源下标递增）与集合都相同。
            assert got == want
            # 同块内不允许重复下标。
            assert len(got) == len(set(got))
            assert got == sorted(got)
    return expected


# ---------------------------------------------------------------------------
# 题目自带夹具
# ---------------------------------------------------------------------------

FIXTURE_LIGHTS = [
    ((0.0, 0.0, 1.0, 1.0), 1.0),
    ((2.0, 2.0, 1.0, 1.0), 0.5),
]


def test_visible_fixture_matches_brute_force():
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    expected = assert_matches_brute(bin_obj, FIXTURE_LIGHTS)
    # 第一道光源在 (0,0) 且半径 1，必然命中 (0,0) 块。
    assert bin_obj.bucket(0, 0) == expected[0][0]
    assert bin_obj.bucket(0, 0) == [0]
    # (3,3) 远离两道光源，必须是空列表。
    assert bin_obj.bucket(3, 3) == []
    assert bin_obj.count() == 2


# ---------------------------------------------------------------------------
# 随机差分：大量网格 / 光源，坐标刻意偏向块边界
# ---------------------------------------------------------------------------

RANDOM_SEEDS = [101, 202, 303, 404, 505]


@pytest.mark.parametrize("seed", RANDOM_SEEDS)
def test_randomized_per_tile_agreement(seed):
    rng = random.Random(seed)
    for _trial in range(40):
        nx = rng.randint(1, 10)
        ny = rng.randint(1, 10)
        w = rng.uniform(1.0, 40.0)
        h = rng.uniform(1.0, 40.0)
        tile_w = w / nx
        tile_h = h / ny
        lights = []
        for _ in range(rng.randint(1, 30)):
            def boundary_biased(step, count, extent):
                if rng.random() < 0.6:
                    # 恰好落在某条网格线附近（含精确落线）。
                    line = rng.randint(0, count)
                    return line * step + rng.uniform(-0.25, 0.25) * step
                return rng.uniform(0.0, extent)

            cx = boundary_biased(tile_w, nx, w)
            cy = boundary_biased(tile_h, ny, h)
            radius = rng.uniform(1e-4, max(w, h) * 0.8)
            lights.append(((cx, cy, rng.uniform(-1, 1), rng.uniform(-1, 1)), radius))

        bin_obj = TileBin(nx, ny, w, h)
        assert_matches_brute(bin_obj, lights)


def test_fractional_tile_size_exact_boundary_consistency():
    # w=1、nx=3 时块宽 1/3 无法用二进制精确表示；两套同公式实现仍须一致。
    lights = [
        ((1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0), 1e-9),   # 圆心在内部边界浮点位置
        ((1.0 / 3.0, 0.0, 0.0, 0.0), 1.0 / 3.0),    # 与 x=1/3 切线重合
        ((0.0, 0.0, 0.0, 0.0), 1.0),                # 原点角点大圆
    ]
    bin_obj = TileBin(3, 3, 1.0, 1.0)
    assert_matches_brute(bin_obj, lights)


# ---------------------------------------------------------------------------
# 边界 / 角点 / 相切
# ---------------------------------------------------------------------------

def test_light_at_tile_corner_hits_all_adjacent_tiles_once_each():
    # 4x4 网格覆盖 4x4，块边长 1；(1,1) 是四块的公共角。
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    lights = [((1.0, 1.0, 1.0, 1.0), 1.0)]
    expected = assert_matches_brute(bin_obj, lights)

    adjacent = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for i, j in adjacent:
        bucket = bin_obj.bucket(i, j)
        assert 0 in bucket
        assert bucket.count(0) == 1  # 同块不重复
        assert expected[i][j] == bucket

    # 所有包含该光源的块都恰好记录一次下标 0。
    containing = [
        (i, j)
        for i in range(4)
        for j in range(4)
        if 0 in bin_obj.bucket(i, j)
    ]
    assert len(containing) == sum(
        1 for i in range(4) for j in range(4) if 0 in expected[i][j]
    )


def test_tangent_light_on_boundary_is_included_by_both_sides():
    # 圆心 (2,0)、半径 1：在 x=1/x=3 处与竖直块边相切，在 (2,1) 与横向边界相切。
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    lights = [((2.0, 0.0, 0.0, 0.0), 1.0)]
    expected = assert_matches_brute(bin_obj, lights)

    touched = [(i, j) for i in range(4) for j in range(4) if bin_obj.bucket(i, j)]
    # 闭区间谓词下，相切点所属的相邻块都必须命中。
    for i, j in [(1, 0), (2, 0), (1, 1), (2, 1)]:
        assert 0 in bin_obj.bucket(i, j), (i, j)
    # 与暴力预言机给出的块集合完全相同。
    assert touched == [
        (i, j)
        for i in range(4)
        for j in range(4)
        if expected[i][j]
    ]


def test_boundary_light_not_double_counted_within_tile():
    rng = random.Random(777)
    for _ in range(50):
        nx = ny = rng.randint(1, 6)
        w = h = float(nx)  # 块边长恰为 1
        lights = []
        for _ in range(rng.randint(1, 20)):
            # 圆心精确取在整数网格线上。
            cx = float(rng.randint(0, nx))
            cy = float(rng.randint(0, ny))
            r = rng.choice([0.0, 0.25, 0.5, 1.0, 2.0])
            if r <= 0.0:
                r = 1e-6
            lights.append(((cx, cy, 0.0, 0.0), r))
        bin_obj = TileBin(nx, ny, w, h)
        assert_matches_brute(bin_obj, lights)


# ---------------------------------------------------------------------------
# 跨多块去重
# ---------------------------------------------------------------------------

def test_single_huge_light_appears_once_per_tile():
    bin_obj = TileBin(8, 8, 8.0, 8.0)
    lights = [((4.0, 4.0, 0.0, 0.0), 100.0)]  # 覆盖全部 64 块
    bin_obj.assign(lights)
    for i in range(8):
        for j in range(8):
            assert bin_obj.bucket(i, j) == [0]


def test_multi_tile_light_dedup_and_index_order():
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    lights = [
        ((0.5, 0.5, 0.0, 0.0), 2.0),  # 跨多块
        ((3.5, 3.5, 0.0, 0.0), 2.0),  # 跨多块
        ((2.0, 2.0, 0.0, 0.0), 0.1),  # 单块附近
    ]
    assert_matches_brute(bin_obj, lights)
    for i in range(4):
        for j in range(4):
            bucket = bin_obj.bucket(i, j)
            assert len(bucket) == len(set(bucket))


# ---------------------------------------------------------------------------
# 空块
# ---------------------------------------------------------------------------

def test_empty_tiles_are_empty_lists_before_and_after_assign():
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    # assign 之前：所有块都是 []，不是 None。
    for i in range(4):
        for j in range(4):
            bucket = bin_obj.bucket(i, j)
            assert bucket == []
            assert bucket is not None

    bin_obj.assign([((0.1, 0.1, 0.0, 0.0), 0.01)])
    # 光源只在 (0,0) 附近；其余 15 块必须仍是空列表。
    non_empty = [
        (i, j)
        for i in range(4)
        for j in range(4)
        if bin_obj.bucket(i, j)
    ]
    assert non_empty == [(0, 0)]
    for i in range(4):
        for j in range(4):
            assert isinstance(bin_obj.bucket(i, j), list)


# ---------------------------------------------------------------------------
# 确定性 / 重复分配 / 入参不变
# ---------------------------------------------------------------------------

def test_assignment_is_deterministic_and_replaceable():
    t1 = TileBin(4, 4, 4.0, 4.0)
    t2 = TileBin(4, 4, 4.0, 4.0)
    assert t1.assign(FIXTURE_LIGHTS) == t2.assign(FIXTURE_LIGHTS)

    bin_obj = TileBin(4, 4, 4.0, 4.0)
    first = bin_obj.assign(FIXTURE_LIGHTS)
    snapshot = [list(col) for col in bin_obj.buckets()]
    second = bin_obj.assign(FIXTURE_LIGHTS)
    assert second == first
    assert snapshot == [[list(b) for b in col] for col in second]
    assert bin_obj.count() == 2

    # 重新分配后旧下标不残留：新光源 (0,0) r=1 按闭区间谓词命中
    # (0,0) 以及相切的 (1,0)、(0,1)，其余块为空；与暴力预言机一致。
    replacement = [((0.0, 0.0, 0.0, 0.0), 1.0)]
    assert_matches_brute(bin_obj, replacement)
    assert bin_obj.count() == 1
    assert bin_obj.bucket(0, 0) == [0]
    assert bin_obj.bucket(1, 0) == [0]   # 在 (1,0) 处与块边相切
    assert bin_obj.bucket(0, 1) == [0]   # 在 (0,1) 处与块边相切
    assert bin_obj.bucket(1, 1) == []     # 到角点 (1,1) 距离 sqrt(2) > 1


def test_assign_does_not_mutate_input():
    lights = [((0.0, 0.0, 1.0, 1.0), 1.0), ((2.0, 2.0, 1.0, 1.0), 0.5)]
    original = [((shape[0], shape[1], shape[2], shape[3]), radius)
                for shape, radius in lights]
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    bin_obj.assign(lights)
    assert lights == original
    # 也接受元组形式的光源序列。
    bin_obj.assign(tuple(FIXTURE_LIGHTS))
    assert bin_obj.count() == 2


# ---------------------------------------------------------------------------
# 非法输入与可区分报错
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "factory",
    [
        lambda: TileBin(0, 4, 4.0, 4.0),
        lambda: TileBin(-1, 4, 4.0, 4.0),
        lambda: TileBin(4, 0, 4.0, 4.0),
        lambda: TileBin(4, 4, 0.0, 4.0),
        lambda: TileBin(4, 4, -3.0, 4.0),
        lambda: TileBin(4, 4, 4.0, 0.0),
        lambda: TileBin(4, 4, float("inf"), 4.0),
        lambda: TileBin(4, 4, float("nan"), 4.0),
        lambda: TileBin(1.5, 4, 4.0, 4.0),
        lambda: TileBin("4", 4, 4.0, 4.0),
    ],
)
def test_illegal_tile_size_raises_distinct_type(factory):
    # 题面自带冒烟测试只要求 ValueError；这里进一步要求专用类型。
    with pytest.raises(InvalidTileSizeError):
        factory()
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "radius",
    [0.0, -1.0, -0.5, float("nan"), float("inf"), -float("inf"), "1.0", None],
)
def test_illegal_light_radius_raises_distinct_type(radius):
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    with pytest.raises(InvalidLightRadiusError):
        bin_obj.assign([((0.0, 0.0, 1.0, 1.0), radius)])
    # 半径错误绝不能被归类为块尺寸错误。
    with pytest.raises(ValueError) as exc_info:
        bin_obj.assign([((0.0, 0.0, 1.0, 1.0), radius)])
    assert not isinstance(exc_info.value, InvalidTileSizeError)


@pytest.mark.parametrize(
    "lights",
    [
        [],
        [((float("nan"), 0.0, 1.0, 1.0), 1.0)],
        [((0.0, float("inf"), 1.0, 1.0), 1.0)],
        [((0.0, 0.0, float("nan"), 1.0), 1.0)],
        [((0.0, 0.0), 1.0)],                 # shape 分量不足
        [((0.0, 0.0, 1.0, 1.0, 2.0), 1.0)],  # shape 分量过多
        [("not-a-shape", 1.0)],
        [((0.0, 0.0, 1.0, 1.0))],            # 缺少 radius
        "not-a-list",
    ],
)
def test_illegal_light_structure_raises_invalid_light(lights):
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    with pytest.raises(InvalidLightError):
        bin_obj.assign(lights)


def test_error_types_are_distinguishable_value_error_subclasses():
    assert issubclass(TileBinError, ValueError)
    assert issubclass(InvalidTileSizeError, TileBinError)
    assert issubclass(InvalidLightError, TileBinError)
    assert issubclass(InvalidLightRadiusError, InvalidLightError)
    assert InvalidTileSizeError is not InvalidLightRadiusError
    assert not issubclass(InvalidTileSizeError, InvalidLightError)
    # 两类错误可以按类型分别捕获。
    try:
        TileBin(0, 4, 4.0, 4.0)
    except InvalidTileSizeError:
        pass
    else:  # pragma: no cover
        pytest.fail("expected InvalidTileSizeError")

    try:
        TileBin(4, 4, 4.0, 4.0).assign([((0.0, 0.0, 1.0, 1.0), 0.0)])
    except InvalidLightRadiusError:
        pass
    else:  # pragma: no cover
        pytest.fail("expected InvalidLightRadiusError")


def test_bucket_index_validation():
    bin_obj = TileBin(4, 4, 4.0, 4.0)
    for bad in [(4, 0), (-1, 0), (0, 4), (0, -1), (True, 0), ("1", 0), (1.5, 0)]:
        with pytest.raises(IndexError):
            bin_obj.bucket(*bad)
    assert bin_obj.bucket(0, 0) == []
    assert bin_obj.bucket(3, 3) == []


# ---------------------------------------------------------------------------
# 性能：1 万光源 × 64 块，assign 必须在 500 ms 内
# ---------------------------------------------------------------------------

def test_perf_10000_lights_64_tiles_under_500ms():
    rng = random.Random(0)
    lights = [
        ((rng.uniform(0.0, 8.0), rng.uniform(0.0, 8.0), 0.0, 0.0), 1.0)
        for _ in range(10_000)
    ]
    bin_obj = TileBin(8, 8, 8.0, 8.0)  # 正好 64 块

    started = time.perf_counter()
    bin_obj.assign(lights)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    total_entries = sum(
        len(bin_obj.bucket(i, j))
        for i in range(8)
        for j in range(8)
    )
    assert total_entries > 0
    # 所有块内无重复下标。
    for i in range(8):
        for j in range(8):
            bucket = bin_obj.bucket(i, j)
            assert len(bucket) == len(set(bucket))

    assert elapsed_ms < 500.0, "assign 耗时 %.1f ms 超过 500 ms 上限" % elapsed_ms


def test_perf_10000_lights_wide_radii_still_fast_and_correct():
    rng = random.Random(9)
    lights = [
        (
            (rng.uniform(0.0, 8.0), rng.uniform(0.0, 8.0), 0.0, 0.0),
            rng.uniform(1e-4, 2.0),
        )
        for _ in range(10_000)
    ]
    bin_obj = TileBin(8, 8, 8.0, 8.0)
    started = time.perf_counter()
    bin_obj.assign(lights)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert elapsed_ms < 500.0, "宽半径场景 assign 耗时 %.1f ms" % elapsed_ms
    expected = brute_table(8, 8, 8.0, 8.0, lights)
    for i in range(8):
        for j in range(8):
            assert bin_obj.bucket(i, j) == expected[i][j]
