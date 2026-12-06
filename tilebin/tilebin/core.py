"""tilebin：屏幕分块光照剔除 —— 分块网格 + 每块光源索引表（仅 Python 标准库）。

坐标与网格
----------
分块网格覆盖屏幕/世界矩形 ``[0, w] × [0, h]``：

- ``tiles_x``：x 方向列数，列号 ``i ∈ [0, tiles_x)``；
- ``tiles_y``：y 方向行数，行号 ``j ∈ [0, tiles_y)``；
- 块宽 ``tx = w / tiles_x``，块高 ``ty = h / tiles_y``；
- 块 ``(i, j)`` 占据闭区间矩形
  ``[i*tx, (i+1)*tx] × [j*ty, (j+1)*ty]``。

光源模型
--------
每个光源是 ``(shape, radius)``：``shape`` 是含 4 个有限实数的序列
``(x, y, a, b)``，影响圆圆心取前两个分量 ``(x, y)``（后两个分量是
附加几何参数，同样校验为有限实数，但不参与二维剔除）；``radius`` 是
影响圆半径，必须是正的有限实数。

剔除谓词
~~~~~~~~
圆与轴对齐块矩形的闭区间相交测试：取圆心到块矩形的最近点，令
``dx = max(x0-cx, 0, cx-x1)``、``dy = max(y0-cy, 0, cy-y1)``，当
``dx*dx + dy*dy <= radius*radius`` 时光源属于该块。

闭区间语义意味着光源恰好落在块边界上或与块相切时也会计入，因此块
边界处的光源不会漏选；同一光源对同一个块只枚举一次，索引表内天然
去重。实现先由圆包围盒映射出候选块范围（两端各放宽一块以吸收浮点
舍入），再对候选块逐块执行与暴力参考完全相同的谓词。候选范围始终
是全网格扫描的超集，所以每块的光源集合与“逐块暴力相交测试”逐项
一致；浮点运算顺序保持一致，结果为精确相等，远优于题面的 1e-12
容差。

异常区分
--------
- :class:`InvalidTileSizeError`：网格维数非正整数，或世界宽高非正/
  非有限 —— 即“非法块尺寸”。
- :class:`InvalidLightRadiusError`：光源半径非数值、非有限或 ``<= 0``
  —— 即“非法光源半径”。
- :class:`InvalidLightError`：光源列表为空、结构不符或坐标非有限。

三者都继承 :class:`ValueError`，但彼此是不同的类型，可按异常类型
区分报错。
"""

from __future__ import annotations

import math
import operator
from numbers import Real

__all__ = [
    "TileBin",
    "TileBinError",
    "InvalidTileSizeError",
    "InvalidLightError",
    "InvalidLightRadiusError",
]


class TileBinError(ValueError):
    """tilebin 参数错误基类；本身就是 ``ValueError``。"""


class InvalidTileSizeError(TileBinError):
    """非法块尺寸：``tiles_x/tiles_y`` 不是正整数，或 ``w/h`` 不是正有限实数。"""


class InvalidLightError(TileBinError):
    """非法光源输入：光源列表为空、二元组/四元组结构错误或坐标非有限。"""


class InvalidLightRadiusError(InvalidLightError):
    """非法光源半径：不是数值、不是有限实数，或不大于 0。"""


def _positive_int(name, value):
    """把网格维数校验并规范化为正 ``int``；接受整值实数，拒绝 bool 与非有限值。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidTileSizeError("%s 必须是正整数，得到 %r" % (name, value))
    number = float(value)
    integer = int(number)
    if not math.isfinite(number) or number != float(integer) or integer <= 0:
        raise InvalidTileSizeError("%s 必须是正整数，得到 %r" % (name, value))
    return integer


def _positive_finite(name, value):
    """把世界宽高校验并规范化为正有限 ``float``；拒绝 bool。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidTileSizeError("%s 必须是正的有限实数，得到 %r" % (name, value))
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidTileSizeError("%s 必须是正的有限实数，得到 %r" % (name, value))
    return number


def _finite_component(value, light_index, component):
    """校验光源 ``shape`` 的一个分量是有限实数，返回 ``float``。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidLightError(
            "light[%d].shape[%d] 必须是有限实数，得到 %r"
            % (light_index, component, value)
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidLightError(
            "light[%d].shape[%d] 必须是有限实数，得到 %r"
            % (light_index, component, value)
        )
    return number


def _parse_lights(lights):
    """校验光源序列，返回 ``[(cx, cy, radius), ...]``；不修改入参。"""
    try:
        raw = list(lights)
    except TypeError:
        raise InvalidLightError(
            "lights 必须是光源序列，得到 %r" % (lights,)
        ) from None

    if not raw:
        # 题面验收明确要求空光源列表报错；注意这与“空块返回空表”是两回事。
        raise InvalidLightError("lights 不能为空：至少需要一个光源")

    parsed = []
    for index, light in enumerate(raw):
        try:
            shape, radius = light
        except (TypeError, ValueError):
            raise InvalidLightError(
                "light[%d] 必须是 (shape, radius) 二元组，得到 %r"
                % (index, light)
            ) from None

        if isinstance(shape, (str, bytes, bytearray)):
            raise InvalidLightError(
                "light[%d].shape 必须是含 4 个数值的序列，得到 %r"
                % (index, shape)
            )
        try:
            components = list(shape)
        except TypeError:
            raise InvalidLightError(
                "light[%d].shape 必须是含 4 个数值的序列，得到 %r"
                % (index, shape)
            ) from None

        if len(components) != 4:
            raise InvalidLightError(
                "light[%d].shape 必须包含 4 个分量 (x, y, a, b)，实际 %d 个: %r"
                % (index, len(components), shape)
            )

        cx = _finite_component(components[0], index, 0)
        cy = _finite_component(components[1], index, 1)
        # 附加几何参数只做校验，保持与题面光源四元组约定一致。
        _finite_component(components[2], index, 2)
        _finite_component(components[3], index, 3)

        if isinstance(radius, bool) or not isinstance(radius, Real):
            raise InvalidLightRadiusError(
                "light[%d].radius 必须是正有限实数，得到 %r"
                % (index, radius)
            )
        radius_value = float(radius)
        if not math.isfinite(radius_value) or radius_value <= 0.0:
            raise InvalidLightRadiusError(
                "light[%d].radius 必须是正有限实数，得到 %r"
                % (index, radius)
            )

        parsed.append((cx, cy, radius_value))
    return parsed


def _candidate_range(lo, hi, cell, count):
    """圆包围盒在某一轴上覆盖的候选块下标范围 ``(first, last)``（已夹紧）。

    把包围盒端点除以块长后取整，再向两侧各放宽一块以吸收浮点舍入；
    若输入非有限或除法异常，退化为整个网格，由精确谓词过滤。
    无候选时返回 ``(0, -1)``。
    """
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(cell)):
        return 0, count - 1
    try:
        lo_quotient = lo / cell
        hi_quotient = hi / cell
    except (OverflowError, ZeroDivisionError):
        return 0, count - 1
    if not (math.isfinite(lo_quotient) and math.isfinite(hi_quotient)):
        return 0, count - 1

    first = math.floor(lo_quotient) - 1
    last = math.floor(hi_quotient) + 1
    if first < 0:
        first = 0
    if last > count - 1:
        last = count - 1
    if first > last:
        return 0, -1
    return first, last


def _as_bucket_index(value, label):
    """把块下标规范化为 ``int``；拒绝 bool、非整数对象，非法时抛 ``IndexError``。"""
    if isinstance(value, bool):
        raise IndexError("%s必须是整数下标，得到 %r" % (label, value))
    try:
        return operator.index(value)
    except TypeError:
        raise IndexError("%s必须是整数下标，得到 %r" % (label, value)) from None


class TileBin:
    """屏幕分块光照剔除器：为每个分块维护光源输入下标的索引表。"""

    __slots__ = (
        "_tiles_x",
        "_tiles_y",
        "_width",
        "_height",
        "_tile_w",
        "_tile_h",
        "_table",
        "_lights",
        "_light_count",
    )

    def __init__(self, tiles_x, tiles_y, w, h):
        """建立 ``tiles_x`` 列 × ``tiles_y`` 行、覆盖 ``[0,w]×[0,h]`` 的分块网格。"""
        self._tiles_x = _positive_int("tiles_x", tiles_x)
        self._tiles_y = _positive_int("tiles_y", tiles_y)
        self._width = _positive_finite("w", w)
        self._height = _positive_finite("h", h)
        self._tile_w = self._width / self._tiles_x
        self._tile_h = self._height / self._tiles_y

        # 二维索引表：_table[i][j] 是块 (列 i, 行 j) 的光源下标列表。
        # 构造时即建立全部空块，因此 assign() 之前调用 bucket() 也返回 []。
        self._table = [
            [[] for _ in range(self._tiles_y)]
            for _ in range(self._tiles_x)
        ]
        self._lights = ()
        self._light_count = 0

    # -- 只读网格信息 -------------------------------------------------

    @property
    def tiles_x(self):
        """x 方向列数。"""
        return self._tiles_x

    @property
    def tiles_y(self):
        """y 方向行数。"""
        return self._tiles_y

    @property
    def width(self):
        """网格覆盖宽度 ``w``。"""
        return self._width

    @property
    def height(self):
        """网格覆盖高度 ``h``。"""
        return self._height

    @property
    def tile_width(self):
        """单块宽度 ``w / tiles_x``。"""
        return self._tile_w

    @property
    def tile_height(self):
        """单块高度 ``h / tiles_y``。"""
        return self._tile_h

    # -- 核心 API -----------------------------------------------------

    def assign(self, lights):
        """校验光源并重建每块光源索引表。

        返回二维表 ``table[i][j]``：每个元素是落在块 ``(i, j)`` 内的
        光源在输入序列中的下标（``int``），同一块内按下标递增且不重复；
        空块为 ``[]``（永不为 ``None``）。重复调用会整体替换旧索引。
        """
        parsed = _parse_lights(lights)

        nx = self._tiles_x
        ny = self._tiles_y
        tile_w = self._tile_w
        tile_h = self._tile_h
        table = [[[] for _ in range(ny)] for _ in range(nx)]

        for light_index, (cx, cy, radius) in enumerate(parsed):
            radius_sq = radius * radius

            ix0, ix1 = _candidate_range(cx - radius, cx + radius, tile_w, nx)
            if ix0 > ix1:
                continue
            jy0, jy1 = _candidate_range(cy - radius, cy + radius, tile_h, ny)
            if jy0 > jy1:
                continue

            for i in range(ix0, ix1 + 1):
                x0 = i * tile_w
                x1 = (i + 1) * tile_w
                if cx < x0:
                    dx = x0 - cx
                elif cx > x1:
                    dx = cx - x1
                else:
                    dx = 0.0
                dx_sq = dx * dx

                column = table[i]
                for j in range(jy0, jy1 + 1):
                    y0 = j * tile_h
                    y1 = (j + 1) * tile_h
                    if cy < y0:
                        dy = y0 - cy
                    elif cy > y1:
                        dy = cy - y1
                    else:
                        dy = 0.0

                    # 与逐块暴力相交测试完全相同的闭区间圆-AABB 谓词。
                    if dx_sq + dy * dy <= radius_sq:
                        # 每个光源对每个 (i, j) 只到达一次，同块内天然去重。
                        column[j].append(light_index)

        self._table = table
        self._lights = parsed
        self._light_count = len(parsed)
        return table

    def bucket(self, i, j):
        """返回块 ``(i, j)`` 的光源下标列表（列表，永不为 ``None``）。

        ``i`` 为 x 向列号（``0 <= i < tiles_x``），``j`` 为 y 向行号
        （``0 <= j < tiles_y``）。下标非整数或越界时抛 ``IndexError``。
        返回的是内部索引表中的活列表，调用方不应修改。
        """
        i = _as_bucket_index(i, "块列下标")
        j = _as_bucket_index(j, "块行下标")
        if not 0 <= i < self._tiles_x:
            raise IndexError(
                "块列下标越界: %r（合法范围 0..%d）" % (i, self._tiles_x - 1)
            )
        if not 0 <= j < self._tiles_y:
            raise IndexError(
                "块行下标越界: %r（合法范围 0..%d）" % (j, self._tiles_y - 1)
            )
        return self._table[i][j]

    def count(self):
        """最近一次 :meth:`assign` 分配的光源数量；尚未分配时为 ``0``。"""
        return self._light_count

    def buckets(self):
        """返回当前索引表的独立快照（各块为新列表，修改快照不影响内部表）。"""
        return [[list(bucket) for bucket in column] for column in self._table]

    def __repr__(self):
        return (
            "TileBin(tiles_x=%d, tiles_y=%d, w=%r, h=%r, lights=%d)"
            % (self._tiles_x, self._tiles_y, self._width, self._height,
               self._light_count)
        )
