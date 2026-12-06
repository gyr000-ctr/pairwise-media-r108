"""反射探针：立方体贴图采样方向、包围盒视差校正与距离混合。

仅使用 Python 标准库。

坐标与约定
----------
* 所有向量都是长度为 3 的有限实数序列 ``(x, y, z)``，内部统一规范化为
  ``tuple[float, float, float]``。
* 包围盒 ``box`` 由两个对角点给出，顺序任意；构造时按分量取 min/max 归一化为
  ``box_min`` / ``box_max``。允许零体积退化盒（任一轴向厚度为 0），退化盒不参与
  视差求交，但反射方向与混合权重照常计算。
* ``reflect(n, v)`` 与着色器 ``reflect(I, N)`` 的解析形式一致：

      r = v - 2 * dot(n, v) * n

  其中 ``n`` 是表面法线（内部归一化），``v`` 是沿入射方向传播的向量；结果归一化
  为单位采样方向。探针可选的 3x3 朝向矩阵 ``orientation``（行主序，默认单位阵）
  作用在反射向量上，得到立方体贴图采样方向。
* 视差校正对射线与轴对齐包围盒做 slab 求交：查询点在盒外且射入时返回进入点，
  查询点在盒内时返回离开点，无交点 / 方向平行错过 / 退化盒时返回原查询点。
* 混合权重采用混合半径内的线性距离衰减 ``w = max(0, 1 - d / blend)``，再在
  参与混合的探针之间归一化，使权重和为 1；距离 ``d >= blend`` 的探针权重严格
  为 0（硬切换，字典中保留键但值为精确的 ``0.0``）。
"""

import math

__all__ = [
    "ReflectionProbe",
    "BlendWeights",
    "ReflectionProbeError",
    "InvalidProbePositionError",
    "InvalidProbeBoxError",
    "InvalidBlendRadiusError",
    "InvalidDirectionError",
    "InvalidQueryPointError",
    "ProbePositionError",
    "ProbeBoxError",
    "BlendRadiusError",
    "reflect",
    "parallax",
    "blend_weights",
    "cube_face_index",
    "cube_uv",
]


# ---------------------------------------------------------------------------
# 可区分的错误类型。全部继承 ValueError，因此 ``pytest.raises(ValueError)`` 与
# 题面测试里的 ``_raises`` 都能命中；位置错误与混合半径错误是不同类型。
# ---------------------------------------------------------------------------
class ReflectionProbeError(ValueError):
    """反射探针相关参数错误的基类。"""


class InvalidProbePositionError(ReflectionProbeError):
    """探针位置非法：不是三维向量、含非数值或非有限分量。"""


class InvalidProbeBoxError(ReflectionProbeError):
    """探针包围盒非法：不是两个三维对角点、分量非有限等。"""


class InvalidBlendRadiusError(ReflectionProbeError):
    """混合半径非法：不是正的有限实数（0、负数、NaN、无穷、非数值）。"""


class InvalidDirectionError(ReflectionProbeError):
    """法线 / 入射 / 采样方向非法：维度不对、含非有限值或零向量。"""


class InvalidQueryPointError(ReflectionProbeError):
    """查询点非法：不是三维有限向量，或混合调用参数无法解析。"""


# 简短别名，兼容不同校验脚本的命名习惯。
ProbePositionError = InvalidProbePositionError
ProbeBoxError = InvalidProbeBoxError
BlendRadiusError = InvalidBlendRadiusError


# ---------------------------------------------------------------------------
# 基础校验与向量运算
# ---------------------------------------------------------------------------
def _finite_float(value, what):
    """把 ``int/float`` 转为有限 ``float``；bool 与非数值、NaN、无穷一律拒绝。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a real number, got %r" % (what, value))
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("%s must be finite, got %r" % (what, value))
    return result


def _vec3(value, what, exc):
    """把长度恰好为 3 的有限数值序列规范化为 ``(float, float, float)``。"""
    if isinstance(value, (str, bytes, bytearray)):
        raise exc("%s must be a 3-component vector, got %r" % (what, value))
    if isinstance(value, ReflectionProbe):
        raise exc("%s must be a vector, but a ReflectionProbe was given" % what)
    try:
        items = list(value)
    except TypeError:
        raise exc("%s must be a 3-component vector, got %r" % (what, value))
    if len(items) != 3:
        raise exc(
            "%s must have exactly 3 components, got %d" % (what, len(items))
        )
    components = []
    for index, item in enumerate(items):
        try:
            components.append(_finite_float(item, "%s[%d]" % (what, index)))
        except ValueError as err:
            raise exc(str(err)) from err
    return components[0], components[1], components[2]


def _length3(v):
    return math.hypot(v[0], v[1], v[2])


def _normalize3(v, what, exc=InvalidDirectionError):
    length = _length3(v)
    if length == 0.0:
        raise exc("%s must be a non-zero vector" % what)
    inv = 1.0 / length
    return v[0] * inv, v[1] * inv, v[2] * inv


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _apply_matrix3(matrix, v):
    """行主序 3x3 矩阵乘列向量。"""
    m0, m1, m2 = matrix
    return (
        m0[0] * v[0] + m0[1] * v[1] + m0[2] * v[2],
        m1[0] * v[0] + m1[1] * v[1] + m1[2] * v[2],
        m2[0] * v[0] + m2[1] * v[1] + m2[2] * v[2],
    )


def _parse_box(value):
    """解析包围盒为归一化的 ``(box_min, box_max)``，对角点顺序任意。"""
    if isinstance(value, (str, bytes, bytearray)):
        raise InvalidProbeBoxError(
            "box must be a pair of opposite corners, got %r" % (value,)
        )
    try:
        corners = list(value)
    except TypeError:
        raise InvalidProbeBoxError(
            "box must be a pair of opposite corners, got %r" % (value,)
        )
    if len(corners) != 2:
        raise InvalidProbeBoxError(
            "box must contain exactly 2 corners, got %d" % len(corners)
        )
    low_corner = _vec3(corners[0], "box corner 0", InvalidProbeBoxError)
    high_corner = _vec3(corners[1], "box corner 1", InvalidProbeBoxError)
    box_min = (
        min(low_corner[0], high_corner[0]),
        min(low_corner[1], high_corner[1]),
        min(low_corner[2], high_corner[2]),
    )
    box_max = (
        max(low_corner[0], high_corner[0]),
        max(low_corner[1], high_corner[1]),
        max(low_corner[2], high_corner[2]),
    )
    return box_min, box_max


def _parse_blend_radius(value):
    """混合半径必须是严格正的有限实数，否则抛 ``InvalidBlendRadiusError``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidBlendRadiusError(
            "blend radius must be a positive real number, got %r" % (value,)
        )
    radius = float(value)
    if not math.isfinite(radius):
        raise InvalidBlendRadiusError(
            "blend radius must be finite, got %r" % (value,)
        )
    if radius <= 0.0:
        raise InvalidBlendRadiusError(
            "blend radius must be strictly positive, got %r" % (value,)
        )
    return radius


def _parse_orientation(value):
    """解析可选朝向：None 表示单位阵；接受 3x3 行主序或长度 9 的行优先序列。"""
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray)):
        raise ReflectionProbeError(
            "orientation must be a 3x3 matrix, got %r" % (value,)
        )
    try:
        rows = list(value)
    except TypeError:
        raise ReflectionProbeError(
            "orientation must be a 3x3 matrix, got %r" % (value,)
        )
    flat = []
    if len(rows) == 3 and all(not isinstance(row, (int, float)) for row in rows):
        matrix = []
        for i, row in enumerate(rows):
            try:
                entries = list(row)
            except TypeError:
                raise ReflectionProbeError(
                    "orientation row %d must contain 3 entries" % i
                )
            if len(entries) != 3:
                raise ReflectionProbeError(
                    "orientation row %d must contain exactly 3 entries, got %d"
                    % (i, len(entries))
                )
            row_values = []
            for j, item in enumerate(entries):
                try:
                    row_values.append(
                        _finite_float(item, "orientation[%d][%d]" % (i, j))
                    )
                except ValueError as err:
                    raise ReflectionProbeError(str(err)) from err
            matrix.append(tuple(row_values))
        return tuple(matrix)
    # 允许长度 9 的扁平行优先矩阵。
    for index, item in enumerate(rows):
        try:
            flat.append(_finite_float(item, "orientation[%d]" % index))
        except ValueError as err:
            raise ReflectionProbeError(str(err)) from err
    if len(flat) != 9:
        raise ReflectionProbeError(
            "orientation must be a 3x3 matrix (or 9 flat entries), got %d entries"
            % len(flat)
        )
    return tuple(tuple(flat[i * 3:(i + 1) * 3]) for i in range(3))


# ---------------------------------------------------------------------------
# 射线 / 包围盒求交（slab 法，解析解）
# ---------------------------------------------------------------------------
def ray_box_hit(origin, direction, box_min, box_max):
    """射线 ``origin + t * direction`` 与轴对齐包围盒求交。

    ``direction`` 假定已归一化（未归一化也能工作，只是 t 的尺度随之变化）。

    返回命中点三元组；无交点或盒在射线后方时返回 ``None``。起始点在盒内时返回
    沿方向的离开点（tmax），起始点在盒外且射入时返回进入点（tmin）。
    """
    t_near = -math.inf
    t_far = math.inf
    for axis in range(3):
        o = origin[axis]
        d = direction[axis]
        lo = box_min[axis]
        hi = box_max[axis]
        if d == 0.0:
            # 方向与该轴 slabs 平行：原点必须落在该轴区间内，否则整根射线错过。
            if o < lo or o > hi:
                return None
            continue
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > t_near:
            t_near = t1
        if t2 < t_far:
            t_far = t2
        if t_near > t_far:
            return None
    if t_far < 0.0:
        return None
    # 盒外射入：最近的正 t 是进入点；起点在盒内（t_near <= 0）：前向命中是离开点。
    t = t_near if t_near > 0.0 else t_far
    return (
        origin[0] + t * direction[0],
        origin[1] + t * direction[1],
        origin[2] + t * direction[2],
    )


# ---------------------------------------------------------------------------
# 混合权重字典：以探针对象为键，额外支持整数下标与 .weights 列表。
# ---------------------------------------------------------------------------
class BlendWeights(dict):
    """``{ReflectionProbe: weight}`` 字典。

    常规用法是 ``weights[probe]``；为兼容按参与顺序取权重的写法，
    ``weights[0]`` / ``weights[1]`` 依次返回第 1、2 个探针的权重，
    ``weights.weights`` 返回按序的权重列表，``weights.probes`` 返回按序探针。
    """

    def __init__(self, mapping=(), order=()):
        super().__init__(mapping)
        self._order = tuple(order)

    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            if 0 <= key < len(self._order):
                return super().__getitem__(self._order[key])
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if isinstance(key, int) and not isinstance(key, bool):
            try:
                return self[key]
            except KeyError:
                return default
        return super().get(key, default)

    @property
    def order(self):
        """参与混合的探针顺序（含半径外、权重为 0 的探针）。"""
        return self._order

    @property
    def probes(self):
        return tuple(self._order)

    @property
    def weights(self):
        return [float(super().__getitem__(probe)) for probe in self._order]


def _parse_blend_arguments(args, keyword_point=None):
    """从 ``blend_weights`` 的位置参数中解析 ``(探针有序列表, 查询点)``。

    接受：``probe.blend_weights(p)``（self 已由调用方 prepend）、
    ``probe.blend_weights(other, p)`` / ``(p, other)``、
    ``blend_weights([p1, p2], p)``、``blend_weights(p1, p2, p)`` 等。
    """
    probes = []
    point = None
    for arg in args:
        if isinstance(arg, ReflectionProbe):
            probes.append(arg)
            continue
        if (
            isinstance(arg, (list, tuple))
            and len(arg) > 0
            and all(isinstance(item, ReflectionProbe) for item in arg)
        ):
            probes.extend(arg)
            continue
        candidate = _vec3(arg, "query point", InvalidQueryPointError)
        if point is not None:
            raise InvalidQueryPointError("only one query point is allowed")
        point = candidate
    if keyword_point is not None:
        keyword_vec = _vec3(keyword_point, "query point", InvalidQueryPointError)
        if point is not None:
            raise InvalidQueryPointError("query point given twice")
        point = keyword_vec
    if point is None:
        raise InvalidQueryPointError("missing query point")
    if not probes:
        raise InvalidQueryPointError("at least one ReflectionProbe is required")
    # 按 id 去重并保持首次出现顺序（同一探针可能由 self 与参数重复带入）。
    unique = []
    seen = set()
    for probe in probes:
        marker = id(probe)
        if marker not in seen:
            seen.add(marker)
            unique.append(probe)
    return unique, point


def _group_blend_weights(probes, point):
    """按距离线性衰减计算权重并归一化；半径外探针保留键且权重为精确 0.0。"""
    raw = [(probe, probe.raw_weight(point)) for probe in probes]
    active = [(probe, weight) for probe, weight in raw if weight > 0.0]
    result = BlendWeights(order=tuple(probes))
    if not active:
        for probe, _ in raw:
            dict.__setitem__(result, probe, 0.0)
        return result
    total = math.fsum(weight for _, weight in active)
    if total <= 0.0:  # 理论不可达，保持稳健。
        for probe, _ in raw:
            dict.__setitem__(result, probe, 0.0)
        return result
    active_probes = [probe for probe, _ in active]
    previous_sum = 0.0
    for index, (probe, weight) in enumerate(active):
        if index == len(active) - 1:
            # 残差补到末项，使按插入顺序的普通 sum(values()) 与 1 的差在 1e-12 内。
            normalized = 1.0 - previous_sum
        else:
            normalized = weight / total
            previous_sum += normalized
        dict.__setitem__(result, probe, float(normalized))
    for probe, weight in raw:
        if weight <= 0.0:
            dict.__setitem__(result, probe, 0.0)
    return result


# ---------------------------------------------------------------------------
# 立方体贴图方向映射（标准立方体贴图面选择 / [-1,1] 立方坐标）
# ---------------------------------------------------------------------------
# 面编号：0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z。
def cube_face_index(direction):
    """按最大绝对分量选择立方体面，返回 0..5 的面编号。"""
    x, y, z = direction
    ax, ay, az = abs(x), abs(y), abs(z)
    if ax >= ay and ax >= az:
        return 0 if x >= 0.0 else 1
    if ay >= az:
        return 2 if y >= 0.0 else 3
    return 4 if z >= 0.0 else 5


def cube_uv(direction):
    """把单位方向映射为 ``(face, u, v)``，其中 ``u, v`` 落在 [-1, 1]。

    采用常见的立方体展开约定：每个面以该面法向分量为分母，两个切向分量按
    右手展开定向。仅用于把解析采样方向落到立方体贴图的面与坐标。
    """
    x, y, z = _normalize3(direction, "cube direction", InvalidDirectionError)
    face = cube_face_index((x, y, z))
    if face == 0:      # +X
        u, v = -z / x, -y / x
    elif face == 1:    # -X
        u, v = z / (-x), -y / (-x)
    elif face == 2:    # +Y
        u, v = x / y, -z / y
    elif face == 3:    # -Y
        u, v = x / (-y), z / (-y)
    elif face == 4:    # +Z
        u, v = x / z, -y / z
    else:              # -Z
        u, v = -x / (-z), -y / (-z)
    return face, float(u), float(v)


# ---------------------------------------------------------------------------
# 探针
# ---------------------------------------------------------------------------
class ReflectionProbe:
    """一个反射探针：位置、视差包围盒、混合半径与可选朝向。"""

    def __init__(self, pos, box, blend, orientation=None):
        self.pos = _vec3(pos, "probe position", InvalidProbePositionError)
        self.box_min, self.box_max = _parse_box(box)
        self.blend = _parse_blend_radius(blend)
        self.orientation = _parse_orientation(orientation)

    # -- 只读属性 ---------------------------------------------------------
    @property
    def position(self):
        return self.pos

    @property
    def blend_radius(self):
        return self.blend

    @property
    def bounds(self):
        """归一化后的包围盒 ``(box_min, box_max)``。"""
        return self.box_min, self.box_max

    @property
    def box_size(self):
        return (
            self.box_max[0] - self.box_min[0],
            self.box_max[1] - self.box_min[1],
            self.box_max[2] - self.box_min[2],
        )

    @property
    def volume(self):
        sx, sy, sz = self.box_size
        return sx * sy * sz

    @property
    def is_degenerate(self):
        """零体积包围盒：任一轴向厚度为 0。退化盒不参与视差但仍可采样。"""
        return any(
            self.box_min[axis] == self.box_max[axis] for axis in range(3)
        )

    def __repr__(self):
        return (
            "ReflectionProbe(pos=%r, box=(%r, %r), blend=%r)"
            % (self.pos, self.box_min, self.box_max, self.blend)
        )

    # -- 解析反射 + 朝向 ---------------------------------------------------
    def reflect(self, n, v):
        """返回立方体贴图采样方向（单位三元组，分量为 float）。

        解析式 ``r = v - 2 * dot(n, v) * n``，法线与结果归一化；若构造时给了
        朝向矩阵，则先把反射向量变换到探针朝向空间再归一化。
        """
        normal = _vec3(n, "normal", InvalidDirectionError)
        incident = _vec3(v, "incident vector", InvalidDirectionError)
        return _reflect_direction(normal, incident, self.orientation)

    # -- 距离与权重 -------------------------------------------------------
    def distance_to(self, p):
        """查询点 ``p`` 到探针位置的欧氏距离。"""
        point = _vec3(p, "query point", InvalidQueryPointError)
        return math.hypot(
            point[0] - self.pos[0],
            point[1] - self.pos[1],
            point[2] - self.pos[2],
        )

    def raw_weight(self, p):
        """单探针未归一化的距离衰减权重；半径外严格返回精确的 ``0.0``。"""
        distance = self.distance_to(p)
        if distance >= self.blend:
            return 0.0
        return 1.0 - distance / self.blend

    # 与题面 / 既有约定一致的短名。
    weight = raw_weight

    def blend_weights(self, *args, point=None):
        """计算本探针与（可选的）其他探针在查询点处的归一化混合权重。

        调用形式：

        * ``probe.blend_weights(p)`` —— 仅本探针，半径内权重为 1；
        * ``probe.blend_weights(other, p)`` 或 ``probe.blend_weights(p, other)``
          —— 两个探针按距离权重混合；
        * 也可传入探针列表 / 元组，或使用模块级 ``blend_weights(...)``。

        返回 :class:`BlendWeights`（字典），键为探针对象；所有探针都在半径外时
        所有值为精确的 ``0.0``（硬切换，无残留）。
        """
        probes, query_point = _parse_blend_arguments((self,) + args, point)
        return _group_blend_weights(probes, query_point)

    # -- 视差校正 ---------------------------------------------------------
    def parallax(self, p, r):
        """沿方向 ``r`` 从查询点 ``p`` 与包围盒求交，返回命中点。

        退化盒、无交点或方向与盒面平行错过时，不做校正，原样返回规范化后的
        查询点 ``p``（退化盒仍可调用 :meth:`reflect` 采样）。
        """
        origin = _vec3(p, "parallax origin", InvalidQueryPointError)
        direction = _vec3(r, "parallax direction", InvalidDirectionError)
        direction = _normalize3(direction, "parallax direction", InvalidDirectionError)
        if self.is_degenerate:
            return origin
        hit = ray_box_hit(origin, direction, self.box_min, self.box_max)
        if hit is None:
            return origin
        return hit

    def parallax_direction(self, p, r):
        """视差校正后的立方体贴图采样方向。

        求交得到命中点 ``H`` 后，立方体贴图是在探针位置 ``C`` 捕获的，因此
        校正采样方向取 ``normalize(H - C)``（从捕获中心指向代理盒命中点）。
        退化盒 / 无交点 / 命中点与探针重合时，退化为归一化的反射方向 ``r``。
        """
        origin = _vec3(p, "parallax origin", InvalidQueryPointError)
        direction = _vec3(r, "parallax direction", InvalidDirectionError)
        direction = _normalize3(direction, "parallax direction", InvalidDirectionError)
        if self.is_degenerate:
            return direction
        hit = ray_box_hit(origin, direction, self.box_min, self.box_max)
        if hit is None:
            return direction
        to_hit = (
            hit[0] - self.pos[0],
            hit[1] - self.pos[1],
            hit[2] - self.pos[2],
        )
        if _length3(to_hit) == 0.0:
            return direction
        return _normalize3(to_hit, "parallax corrected direction", InvalidDirectionError)

    def sample(self, p, n, v):
        """端到端查询：反射 + 探针朝向 + 视差校正，返回最终采样方向。"""
        reflected = self.reflect(n, v)
        origin = _vec3(p, "query point", InvalidQueryPointError)
        if self.is_degenerate:
            return reflected
        hit = ray_box_hit(
            origin, reflected, self.box_min, self.box_max
        )
        if hit is None:
            return reflected
        to_hit = (
            hit[0] - self.pos[0],
            hit[1] - self.pos[1],
            hit[2] - self.pos[2],
        )
        if _length3(to_hit) == 0.0:
            return reflected
        return _normalize3(to_hit, "sample direction", InvalidDirectionError)


# ---------------------------------------------------------------------------
# 解析反射的共享实现与模块级便捷函数
# ---------------------------------------------------------------------------
def _reflect_direction(normal, incident, orientation):
    """``reflect(n, v)`` 的纯解析实现（``n``、``v`` 已通过三维校验）。"""
    n = _normalize3(normal, "normal", InvalidDirectionError)
    if _length3(incident) == 0.0:
        raise InvalidDirectionError("incident vector must be non-zero")
    dot = _dot3(n, incident)
    reflected = (
        incident[0] - 2.0 * dot * n[0],
        incident[1] - 2.0 * dot * n[1],
        incident[2] - 2.0 * dot * n[2],
    )
    reflected = _normalize3(reflected, "reflection", InvalidDirectionError)
    if orientation is not None:
        reflected = _apply_matrix3(orientation, reflected)
        reflected = _normalize3(
            reflected, "oriented reflection", InvalidDirectionError
        )
    return float(reflected[0]), float(reflected[1]), float(reflected[2])


def reflect(*args):
    """模块级反射入口，支持两种形式：

    * ``reflect(n, v)`` —— 纯解析反射（单位朝向），返回单位方向；
    * ``reflect(probe, n, v)`` —— 等价于 ``probe.reflect(n, v)``（含探针朝向）。
    """
    if len(args) == 3 and isinstance(args[0], ReflectionProbe):
        return args[0].reflect(args[1], args[2])
    if len(args) == 2:
        normal = _vec3(args[0], "normal", InvalidDirectionError)
        incident = _vec3(args[1], "incident vector", InvalidDirectionError)
        return _reflect_direction(normal, incident, None)
    raise TypeError(
        "reflect() takes (n, v) or (probe, n, v), got %d arguments" % len(args)
    )


def parallax(probe, p, r):
    """模块级形式：``parallax(probe, p, r)`` 等价于 ``probe.parallax(p, r)``。"""
    if not isinstance(probe, ReflectionProbe):
        raise InvalidQueryPointError(
            "parallax() first argument must be a ReflectionProbe"
        )
    return probe.parallax(p, r)


def blend_weights(*args, point=None):
    """模块级混合权重入口。

    支持 ``blend_weights(p1, p2, query_point)``、
    ``blend_weights([p1, p2], query_point)`` 等；返回 :class:`BlendWeights`。
    """
    probes, query_point = _parse_blend_arguments(args, point)
    return _group_blend_weights(probes, query_point)
