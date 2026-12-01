"""reflectionprobe 核心 API（立方体贴图反射探针：视差校正 + 混合半径，仅标准库）。"""

import math

__all__ = [
    "ReflectionProbe",
    "InvalidProbePositionError",
    "InvalidBlendRadiusError",
    "InvalidBoxError",
]


class InvalidProbePositionError(ValueError):
    """非法探针位置（非三维、非数值或含非有限值）。"""


class InvalidBlendRadiusError(ValueError):
    """非法混合半径（非有限值或不大于零）。"""


class InvalidBoxError(ValueError):
    """非法包围盒（角点非三维或含非有限值）。"""


def _as_vec3(v, exc):
    """校验并转换为三维 float 元组；非法时抛出指定异常。"""
    try:
        x, y, z = v
    except (TypeError, ValueError):
        raise exc("expected a 3-component vector, got %r" % (v,)) from None
    try:
        x, y, z = float(x), float(y), float(z)
    except (TypeError, ValueError):
        raise exc("vector components must be numbers, got %r" % (v,)) from None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise exc("vector components must be finite, got %r" % (v,))
    return (x, y, z)


def _normalize(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n == 0.0:
        raise ValueError("zero-length vector cannot be normalized")
    return (v[0] / n, v[1] / n, v[2] / n)


class ReflectionProbe:
    """反射探针：位置 pos、轴对齐包围盒 box、混合半径 blend。"""

    def __init__(self, pos, box, blend):
        """构造。非法位置与非法混合半径抛出可区分的 ValueError 子类。"""
        self._pos = _as_vec3(pos, InvalidProbePositionError)
        try:
            corner_a, corner_b = box
        except (TypeError, ValueError):
            raise InvalidBoxError(
                "box must be a pair of 3-component corners, got %r" % (box,)
            ) from None
        a = _as_vec3(corner_a, InvalidBoxError)
        b = _as_vec3(corner_b, InvalidBoxError)
        self._min = (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))
        self._max = (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))
        try:
            blend = float(blend)
        except (TypeError, ValueError):
            raise InvalidBlendRadiusError(
                "blend radius must be a number, got %r" % (blend,)
            ) from None
        if not math.isfinite(blend) or blend <= 0.0:
            raise InvalidBlendRadiusError(
                "blend radius must be a positive finite number, got %r" % (blend,)
            )
        self._blend = blend
        # 退化包围盒（零体积）不参与视差校正
        self._degenerate = (
            self._max[0] == self._min[0]
            or self._max[1] == self._min[1]
            or self._max[2] == self._min[2]
        )

    @property
    def pos(self):
        return self._pos

    @property
    def box(self):
        return (self._max, self._min)

    @property
    def blend_radius(self):
        return self._blend

    def reflect(self, n, v):
        """反射方向：r = v - 2(n·v)n，归一化后返回三维 float 元组。"""
        n = _normalize(_as_vec3(n, ValueError))
        v = _as_vec3(v, ValueError)
        d = 2.0 * (n[0] * v[0] + n[1] * v[1] + n[2] * v[2])
        r = (v[0] - d * n[0], v[1] - d * n[1], v[2] - d * n[2])
        return _normalize(r)

    def parallax(self, p, d):
        """视差校正：从 p 沿 d 与包围盒求交得命中点，返回 命中点-探针位置 的方向。

        退化包围盒（零体积）或无命中时不做校正，直接返回归一化的 d。
        """
        p = _as_vec3(p, ValueError)
        d = _normalize(_as_vec3(d, ValueError))
        if self._degenerate:
            return d
        mn, mx = self._min, self._max
        tmin, tmax = -math.inf, math.inf
        for i in range(3):
            di = d[i]
            if di == 0.0:
                if p[i] < mn[i] or p[i] > mx[i]:
                    return d  # 平行且在板层外，无命中
                continue
            t1 = (mn[i] - p[i]) / di
            t2 = (mx[i] - p[i]) / di
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return d  # 无命中
        t = tmin if tmin > 0.0 else tmax
        if t <= 0.0:
            return d  # 命中点在射线反方向
        hit = (p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2])
        out = (hit[0] - self._pos[0], hit[1] - self._pos[1], hit[2] - self._pos[2])
        if out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0:
            return d  # 命中点即探针位置，方向未定义，保持原方向
        return _normalize(out)

    def _distance_to_box(self, p):
        """点到包围盒的距离（盒内为 0）。"""
        mn, mx = self._min, self._max
        s = 0.0
        for i in range(3):
            c = p[i]
            if c < mn[i]:
                s += (mn[i] - c) * (mn[i] - c)
            elif c > mx[i]:
                s += (c - mx[i]) * (c - mx[i])
        return math.sqrt(s)

    def blend_weights(self, p):
        """单探针混合权重：{self: w}。混合半径外硬切换为空 dict。"""
        return type(self).blend((self,), p)

    @classmethod
    def blend(cls, probes, p):
        """多探针混合：混合半径内按距离权重混合并归一化（权重和为 1），

        半径外硬切换（权重严格为 0，不残留）。返回 {probe: weight}。
        """
        p = _as_vec3(p, ValueError)
        raw = []
        total = 0.0
        for probe in probes:
            dist = probe._distance_to_box(p)
            if dist >= probe._blend:
                continue  # 混合半径外：硬切换，无残留权重
            w = probe._blend - dist
            raw.append((probe, w))
            total += w
        if total <= 0.0:
            return {}
        return {probe: w / total for probe, w in raw}
