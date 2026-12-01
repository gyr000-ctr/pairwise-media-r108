"""tilebin：屏幕分块光照剔除 + 每块光源索引表（仅使用 Python 标准库）。

模型与坐标约定
--------------
分块网格由 ``tiles_x`` 列（x 向，列号 ``i``）与 ``tiles_y`` 行（y 向，
行号 ``j``）组成，覆盖世界矩形 ``[0, w] × [0, h]``。每块 ``(i, j)``
（``0 <= i < tiles_x``、``0 <= j < tiles_y``）占地

    ``[i * tx, (i + 1) * tx] × [j * ty, (j + 1) * ty]``

其中 ``tx = w / tiles_x``、``ty = h / tiles_y`` 为块宽、块高。

光源输入为 ``lights`` 序列，每项是 ``(shape, radius)``：

* ``shape`` 是一个四元组 ``(x, y, a, b)``，前两个分量 ``(x, y)`` 是光源
  在屏幕世界坐标中的圆心；四个分量都必须是有限实数（其余分量为光源携带
  的附加几何参数，同样接受校验）。
* ``radius`` 是光源影响圆半径，必须是正的有限实数。

剔除判定采用标准的**圆 vs 轴对齐块矩形**相交测试（闭区间，边界相切算
相交，因此块边界上的光源不会漏选）：把圆心到块矩形的最近点距离平方与
``radius ** 2`` 比较，

    ``dx = clamp(cx, x0, x1)`` 方向之差，``dy`` 同理；
    ``dx*dx + dy*dy <= r*r`` 即该光源属于该块。

分配时先用圆的包围盒 ``[cx-r, cx+r] × [cy-r, cy+r]`` 算出候选块范围
（两侧各放宽一块，浮点舍入与极端坐标下退化为全网格扫描），再对候选块
逐一做上面的精确谓词过滤。候选集合是暴力全网格判定的超集，因此每块
得到的光源索引集合与“逐块暴力相交测试”逐项一致。

索引表
------
``assign`` 重建并返回二维索引表 ``table[i][j]``：每个元素是落在该块内的
光源在输入 ``lights`` 中的下标（``int``），按光源下标递增排列。每个光源
对每块至多追加一次（枚举 ``(i, j)`` 配对唯一），所以同块内不会重复；
空块一定是 ``[]`` 而不是 ``None``。``bucket(i, j)`` 返回同一张表中对应
块的列表。

异常
----
``InvalidTileSizeError`` 表示非法块尺寸（网格维数非正整数、世界宽高非
正或非有限）；``InvalidLightRadiusError`` 表示非法光源半径（非有限或
``<= 0``）；``InvalidLightError`` 表示光源结构/坐标非法或光源列表为空。
三者都是 ``ValueError`` 的子类，类型与消息均可区分，且都能被
``except ValueError`` 捕获。
"""

from __future__ import annotations

import math
from numbers import Real

__all__ = [
    "TileBin",
    "TileBinError",
    "InvalidTileSizeError",
    "InvalidLightError",
    "InvalidLightRadiusError",
]


#: 坐标/半径判定使用的数值容差仅用于文档化；集合一致性由同一谓词的
#: 精确浮点比较保证，不引入 epsilon，避免边界用例在两套实现间漂移。
BOUNDARY_EPS = 0.0


class TileBinError(ValueError):
    """tilebin 所有参数错误的基类（本身是 ``ValueError``）。"""


class InvalidTileSizeError(TileBinError):
    """非法块尺寸：网格列/行数不是正整数，或世界宽/高不是正有限实数。"""


class InvalidLightError(TileBinError):
    """非法光源输入：光源列表为空、结构不是 (四元组, 半径) 或坐标非有限。"""


class InvalidLightRadiusError(InvalidLightError):
    """非法光源半径：半径不是数值、非有限或不大于 0。"""


def _as_positive_dim(name, value):
    """把网格维数规范化为正 int；接受整值浮点（如 ``4.0``），拒绝 bool。"""
    if isinstance(value, bool):
        raise InvalidTileSizeError(
            "%s 必须是正整数，得到 bool %r" % (name, value)
        )
    if not isinstance(value, Real):
        raise InvalidTileSizeError(
            "%s 必须是正整数，得到 %s: %r" % (name, type(value).__name__, value)
        )
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        raise InvalidTileSizeError(
            "%s 必须是正整数，得到 %r" % (name, value)
        )
    dimension = int(number)
    if dimension <= 0:
        raise InvalidTileSizeError(
            "%s 必须是正整数，得到 %r" % (name, value)
        )
    return dimension


def _as_positive_world(name, value):
    """把世界宽/高规范化为正有限 float。"""
    if isinstance(value, bool):
        # bool 是 int 的子类；True/False 作为尺寸没有业务意义，按非法处理。
        raise InvalidTileSizeError(
            "%s 必须是正的有限实数，得到 bool %r" % (name, value)
        )
    if not isinstance(value, Real):
        raise InvalidTileSizeError(
            "%s 必须是正的有限实数，得到 %s: %r"
            % (name, type(value).__name__, value)
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise InvalidTileSizeError(
            "%s 必须是正的有限实数，得到 %r" % (name, value)
        )
    return number


def _as_finite_component(value, light_index, component):
    """校验光源四元组中的一个分量为有限实数。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidLightError(
            "light[%d].shape[%d] 必须是有限实数，得到 %s: %r"
            % (light_index, component, type(value).__name__, value)
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidLightError(
            "light[%d].shape[%d] 必须是有限实数，得到 %r"
            % (light_index, component, value)
        )
    return number


def _parse_lights(lights):
    """校验并规范化光源列表，返回 ``[(cx, cy, radius), ...]``。

    不修改调用方传入的序列；空列表按非法光源输入处理（验收用例要求
    ``assign([])`` 抛错）。
    """
    try:
        raw_lights = list(lights)
    except TypeError:
        raise InvalidLightError(
            "lights 必须是光源序列，得到 %r" % (lights,)
        ) from None

    if not raw_lights:
        raise InvalidLightError("lights 不能为空：至少需要一个光源")

    parsed = []
    for index, light in enumerate(raw_lights):
        try:
            shape, radius = light
        except (TypeError, ValueError):
            raise InvalidLightError(
                "light[%d] 必须是 (shape, radius) 二元组，得到 %r"
                % (index, light)
            ) from None

        # shape 必须是恰好 4 个数值分量的序列（字符串/字节串不算）。
        if isinstance(shape, (str, bytes, bytearray)):
            raise InvalidLightError(
                "light[%d].shape 必须是 4 个数值的序列，得到 %r"
                % (index, shape)
            )
        try:
            components = list(shape)
        except TypeError:
            raise InvalidLightError(
                "light[%d].shape 必须是 4 个数值的序列，得到 %r"
                % (index, shape)
            ) from None
        if len(components) != 4:
            raise InvalidLightError(
                "light[%d].shape 必须包含 4 个分量，实际有 %d 个: %r"
                % (index, len(components), shape)
            )

        cx = _as_finite_component(components[0], index, 0)
        cy = _as_finite_component(components[1], index, 1)
        # 第 3、4 分量是光源携带的几何参数，仍需校验为有限数。
        _as_finite_component(components[2], index, 2)
        _as_finite_component(components[3], index, 3)

        if isinstance(radius, bool) or not isinstance(radius, Real):
            raise InvalidLightRadiusError(
                "light[%d].radius 必须是正的有限实数，得到 %s: %r"
                % (index, type(radius).__name__, radius)
            )
        r = float(radius)
        if not math.isfinite(r) or r <= 0.0:
            raise InvalidLightRadiusError(
                "light[%d].radius 必须是正的有限实数，得到 %r"
                % (index, radius)
            )

        parsed.append((cx, cy, r))
    return parsed


def _candidate_range(lo_extent, hi_extent, cell, count):
    """返回圆包围盒覆盖到的候选块下标范围 ``(first, last)``（已夹紧）。

    范围相对精确边界两侧各放宽一块，保证浮点舍入/边界对齐时不会漏掉候选；
    极端坐标导致除法非有限时返回整个网格范围，交由精确谓词过滤。
    """
    if not math.isfinite(lo_extent) or not math.isfinite(hi_extent):
        return 0, count - 1
    try:
        lo_quotient = lo_extent / cell
        hi_quotient = hi_extent / cell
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
        # 包围盒与网格在该轴上无交集（理论上精确谓词也会全部拒绝）。
        return 0, -1
    return first, last


class TileBin:
    """屏幕分块光照剔除器：为每个块维护光源下标索引表。

    参数
    ----
    tiles_x, tiles_y:
        网格列数、行数（正整数）。
    w, h:
        世界坐标宽、高（正有限实数）；块宽 ``w / tiles_x``、
        块高 ``h / tiles_y``。
    """

    __slots__ = (
        "_tiles_x",
        "_tiles_y",
        "_w",
        "_h",
        "_tile_w",
        "_tile_h",
        "_table",
        "_lights",
        "_count",
    )

    def __init__(self, tiles_x, tiles_y, w, h):
        self._tiles_x = _as_positive_dim("tiles_x", tiles_x)
        self._tiles_y = _as_positive_dim("tiles_y", tiles_y)
        self._w = _as_positive_world("w", w)
        self._h = _as_positive_world("h", h)
        self._tile_w = self._w / self._tiles_x
        self._tile_h = self._h / self._tiles_y
        # 二维索引表：_table[i][j] 为块 (i, j) 的光源下标列表。
        # 构造即建好全部空块，bucket() 在 assign() 之前也返回空列表。
        self._table = [
            [[] for _ in range(self._tiles_y)]
            for _ in range(self._tiles_x)
        ]
        self._lights = []
        self._count = 0

    # ---- 只读属性（便于自测与外部核对网格参数） ----
    @property
    def tiles_x(self):
        return self._tiles_x

    @property
    def tiles_y(self):
        return self._tiles_y

    @property
    def width(self):
        return self._w

    @property
    def height(self):
        return self._h

    @property
    def tile_width(self):
        return self._tile_w

    @property
    def tile_height(self):
        return self._tile_h

    def assign(self, lights):
        """分配光源并重建每块的光源索引表。

        返回二维列表 ``table``，``table[i][j]`` 即 :meth:`bucket`
        对块 ``(i, j)`` 返回的同一个列表。返回表的外层长度为
        ``tiles_x``。重复调用会用新的光源集合整体替换旧索引。
        """
        parsed = _parse_lights(lights)

        nx = self._tiles_x
        ny = self._tiles_y
        tx = self._tile_w
        ty = self._tile_h
        table = [[[] for _ in range(ny)] for _ in range(nx)]

        for light_index, (cx, cy, radius) in enumerate(parsed):
            r2 = radius * radius
            ix0, ix1 = _candidate_range(cx - radius, cx + radius, tx, nx)
            if ix1 < ix0:
                continue
            jy0, jy1 = _candidate_range(cy - radius, cy + radius, ty, ny)
            if jy1 < jy0:
                continue

            for i in range(ix0, ix1 + 1):
                x0 = i * tx
                x1 = (i + 1) * tx
                if cx < x0:
                    dx = x0 - cx
                elif cx > x1:
                    dx = cx - x1
                else:
                    dx = 0.0
                dx2 = dx * dx

                column = table[i]
                for j in range(jy0, jy1 + 1):
                    y0 = j * ty
                    y1 = (j + 1) * ty
                    if cy < y0:
                        dy = y0 - cy
                    elif cy > y1:
                        dy = cy - y1
                    else:
                        dy = 0.0
                    if dx2 + dy * dy <= r2:
                        # 每个光源对每个 (i, j) 只枚举一次，天然去重；
                        # 按下标递增处理，保证块内顺序确定。
                        column[j].append(light_index)

        self._table = table
        self._lights = parsed
        self._count = len(parsed)
        return table

    def bucket(self, i, j):
        """返回块 ``(i, j)`` 的光源下标列表（永不为 ``None``）。

        列表按光源输入下标递增；空块返回空列表。下标越界抛出
        ``IndexError``。
        """
        return self._table[i][j]

    def count(self):
        """最近一次 :meth:`assign` 分配的光源数量（int）；未分配时为 0。"""
        return self._count

    def buckets(self):
        """返回当前二维索引表的浅拷贝结构（各块列表为同一批列表的副本）。

        供需要整体快照的调用方使用；:meth:`assign` 的直接返回值才是
        内部维护的活表。
        """
        return [[list(bucket) for bucket in column] for column in self._table]

    def __repr__(self):
        return (
            "TileBin(tiles_x=%d, tiles_y=%d, w=%r, h=%r, lights=%d)"
            % (self._tiles_x, self._tiles_y, self._w, self._h, self._count)
        )
