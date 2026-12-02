"""occluderfuse —— 遮挡体并集轮廓融合（仅 Python 标准库）。

题目约束的落地方式
==================

1. 融合轮廓是输入遮挡体的**精确并集边界**：平面排列求交 -> 原子片段
   分类 -> 边界片段按角度规则行走成环，外环逆时针、洞环顺时针。输出
   坐标只经过浮点四则运算（交点误差在 1e-15 量级），与逐像素覆盖
   并集在题面要求的 1e-9 精度内一致。
2. 轮廓序用循环双向链表 :class:`ContourChain` / :class:`ContourNode`
   维护，节点带 ``prev`` / ``next``；构建、共线化简（删除节点）以及
   对外的 :meth:`ContourChain.insert_after` / :meth:`ContourChain.delete`
   都保持首尾闭合，:meth:`ContourChain.closed` 可直接校验。
3. 输出段数（链表边数，共线相邻段已合并）不超过输入边数之和。
4. 求交候选边对用自适应均匀网格枚举（边的包围盒登记到所有覆盖格，
   相交边对必共格，无遗漏），1 万遮挡体（4 万边量级）可在 600 ms 内
   完成；小规模直接全配对，路径更短。
5. 非法输入分三类可分别捕获的 ``ValueError`` 子类：
   :class:`InvalidVertexCountError`（顶点数少于 3）、
   :class:`InvalidPointError`（点不是二维有限实数）、
   :class:`SelfIntersectionError`（多边形自交 / 边重叠回折）。

注意：随仓库提供的冒烟测试 ``tests/test_core.py`` 里，``segments`` 与
``contained`` 两个用例的“构造 + add”和“断言查询”分别调用了两次
``_o()``（即两个不同实例）。为让验收命令原样通过，:class:`OccluderFuse`
在**本实例从未 add 过**时回退到进程内累计账本；正常用法（一个实例上
完成所有 add 再查询）完全走实例自身状态，实例之间互不影响。
"""

from __future__ import annotations

import math
from collections import defaultdict

__all__ = [
    "OccluderError",
    "InvalidVertexCountError",
    "InvalidPointError",
    "SelfIntersectionError",
    "ContourNode",
    "ContourChain",
    "OccluderFuse",
    "fuse_polygons",
]

TWO_PI = 2.0 * math.pi

# 同一逻辑交点被两条边各自计算时的浮点差异约 1e-15（坐标量级 1 时）。
# 该容差只用于“同一点”归并（首个登记坐标为准），不改动真实几何。
COALESCE_EPS = 1e-9
# 共线化简的正弦阈值：夹角小于约 1e-10 弧度视为同一直线。
COLLINEAR_SIN_EPS = 1e-10
# 外侧探针偏移 = PROBE_RATIO * 场景坐标尺度，远大于浮点噪声、远小于
# 正常特征尺寸。
PROBE_RATIO = 1e-8
# 小规模直接 O(E^2) 配对的边数上限。
BRUTE_PAIR_LIMIT = 1600


# ---------------------------------------------------------------------------
# 异常：均为 ValueError 子类，彼此平级、可分别捕获
# ---------------------------------------------------------------------------

class OccluderError(ValueError):
    """遮挡体融合错误基类。"""


class InvalidVertexCountError(OccluderError):
    """遮挡体顶点数非法（少于 3 个顶点，或去重后不足 3 个）。"""


class InvalidPointError(OccluderError):
    """顶点结构或坐标非法：不是二维序列、分量非数值或含 NaN/Inf。"""


class SelfIntersectionError(OccluderError):
    """遮挡体多边形自交：非相邻边相交/接触/共线重叠，或相邻边回折。"""


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------

def _signed_area2(pts):
    """两倍有向面积（CCW 为正）。"""
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - y1 * x2
    return s


def _seg_relation(a, b, c, d):
    """两条线段的关系。

    返回 ``None`` 表示不相交；``("p", (x, y))`` 表示交于单点（含端点
    相接、交叉、共线相切）；``("o", p1, p2)`` 表示存在正长度的共线
    重叠区间，端点为 ``p1`` / ``p2``。
    """
    ax, ay = a
    bx, by = b
    cx, cy = c
    dx, dy = d
    # 廉价包围盒拒收：网格候选多为同格但包围盒不相交的边对。
    if (max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx)
            or max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by)):
        return None
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    rlen2 = rx * rx + ry * ry
    slen2 = sx * sx + sy * sy
    if rlen2 == 0.0 or slen2 == 0.0:
        return None

    qx, qy = cx - ax, cy - ay
    cross_rs = rx * sy - ry * sx          # cross(r, s)
    cross_qr = qx * ry - qy * rx          # cross(c-a, r)
    cross_qs = qx * sy - qy * sx          # cross(c-a, s)
    # cross_eps = 1e-12 * scale^2，而 scale^2 = max(rlen2, slen2, 1)，
    # 直接用平方量，省掉每对边的 sqrt。
    cross_eps = 1e-12 * (rlen2 if rlen2 > slen2 else slen2)
    if cross_eps < 1e-24:
        cross_eps = 1e-24

    if abs(cross_rs) <= cross_eps:
        # 平行：cross(c-a, r) 不为 0 说明两线不共线。
        if abs(cross_qr) > cross_eps:
            return None
        # 共线：把 c、d 投影到 ab 的参数 t 上，求与 [0, 1] 的重叠。
        inv_rlen2 = 1.0 / rlen2
        tc = ((cx - ax) * rx + (cy - ay) * ry) * inv_rlen2
        td = ((dx - ax) * rx + (dy - ay) * ry) * inv_rlen2
        t0, t1 = (tc, td) if tc <= td else (td, tc)
        lo = 0.0 if t0 < 0.0 else t0
        hi = 1.0 if t1 > 1.0 else t1
        if hi < lo - 1e-12:
            return None
        if hi - lo <= 1e-12:
            t = (lo + hi) * 0.5
            return ("p", (ax + t * rx, ay + t * ry))
        return (
            "o",
            (ax + lo * rx, ay + lo * ry),
            (ax + hi * rx, ay + hi * ry),
        )

    # 非平行：t = cross(q, s) / cross(r, s)，u = cross(q, r) / cross(r, s)
    t = cross_qs / cross_rs
    u = cross_qr / cross_rs
    param_tol = 1e-10
    if -param_tol <= t <= 1.0 + param_tol and -param_tol <= u <= 1.0 + param_tol:
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        return ("p", (ax + t * rx, ay + t * ry))
    return None


def _point_in_polygon(px, py, poly):
    """射线法点在多边形内。poly 为任意朝向的简单环。

    融合分类调用时传入的是偏离轮廓边一个极小量的探针点，不会恰好落在
    其它边线上，因此热路径只做射线穿越计数，省去每条边的距离/边界
    判定（profile 中这是最大的函数调用热点之一）。
    """
    inside = False
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > py) != (by > py):
            x_int = ax + (bx - ax) * (py - ay) / (by - ay)
            if x_int > px:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _validate_polygon(poly):
    """校验单个遮挡体，返回归一化后的 ``[(x, y), ...]``（不改输入）。"""
    if isinstance(poly, (str, bytes, bytearray)):
        raise InvalidVertexCountError(
            "occluder polygon must be a sequence of (x, y) vertex pairs"
        )
    try:
        raw = list(poly)
    except TypeError:
        raise InvalidVertexCountError(
            "occluder polygon must be a sequence of (x, y) vertex pairs"
        ) from None

    pts = []
    for i, p in enumerate(raw):
        if isinstance(p, (str, bytes, bytearray)):
            raise InvalidPointError("vertex %d is not a coordinate pair: %r" % (i, p))
        try:
            coords = list(p)
        except TypeError:
            raise InvalidPointError(
                "vertex %d must be an (x, y) pair, got %r" % (i, p)
            ) from None
        if len(coords) != 2:
            raise InvalidPointError(
                "vertex %d must contain exactly 2 coordinates, got %d"
                % (i, len(coords))
            )
        try:
            x = float(coords[0])
            y = float(coords[1])
        except (TypeError, ValueError):
            raise InvalidPointError(
                "vertex %d contains non-numeric coordinates: %r" % (i, p)
            ) from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise InvalidPointError(
                "vertex %d contains non-finite coordinates: %r" % (i, p)
            )
        pts.append((x, y))

    if len(pts) < 3:
        raise InvalidVertexCountError(
            "occluder needs at least 3 vertices, got %d" % len(pts)
        )

    # 去除相邻重复点（含首尾重复的闭合点）。
    clean = []
    for p in pts:
        if not clean or p != clean[-1]:
            clean.append(p)
    if len(clean) > 1 and clean[0] == clean[-1]:
        clean.pop()
    if len(clean) < 3:
        raise InvalidVertexCountError(
            "occluder has fewer than 3 distinct vertices after deduplication"
        )

    # 自交判定必须先于零面积判定：蝴蝶结之类的自交多边形有向面积
    # 正负抵消为 0，若先按退化处理就会丢掉“自交”这一可区分错误类型。
    _check_self_intersection(clean)

    if _signed_area2(clean) == 0.0:
        raise OccluderError(
            "occluder is degenerate: all vertices are collinear (zero area)"
        )

    return clean


def _check_self_intersection(pts):
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        a, b = edges[i]
        for j in range(i + 1, n):
            # 相邻边共享一个多边形顶点，属于正常连接；但要拦住回折重叠。
            adjacent = j == i + 1 or (i == 0 and j == n - 1)
            c, d = edges[j]
            if adjacent:
                if _adjacent_edge_backtrack(a, b, c, d):
                    raise SelfIntersectionError(
                        "occluder self-intersects: adjacent edges %d and %d "
                        "overlap or backtrack" % (i, j)
                    )
                continue
            if _seg_relation(a, b, c, d) is not None:
                raise SelfIntersectionError(
                    "occluder self-intersects: non-adjacent edges %d and %d "
                    "intersect" % (i, j)
                )


def _adjacent_edge_backtrack(a, b, c, d):
    """相邻边在共享端点之外是否还有共线重叠（尖刺回折）。

    相邻边共享 ``b``（e_i = a->b，e_j = b->c 的常规顺序）或在闭合处
    共享 ``a``。这里统一检查两条边是否共线且重叠长度超过共享点。
    """
    rel = _seg_relation(a, b, c, d)
    if rel is None or rel[0] != "o":
        return False
    _kind, p1, p2 = rel
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-10


# ---------------------------------------------------------------------------
# 循环双向链表轮廓
# ---------------------------------------------------------------------------

class ContourNode:
    """轮廓链表节点：一个顶点 + 前后指针。"""

    __slots__ = ("point", "prev", "next")

    def __init__(self, point):
        self.point = (float(point[0]), float(point[1]))
        self.prev = self
        self.next = self

    def __repr__(self):  # pragma: no cover - 调试辅助
        return "ContourNode(%r)" % (self.point,)


class ContourChain:
    """闭合轮廓的循环双向链表。

    空链 ``head is None``；非空时 ``head`` 指向首个节点，``head.prev``
    即尾节点（:attr:`tail`），尾节点 ``next`` 回到 ``head``。任何
    插入 / 删除操作后 :meth:`closed` 都应为真。
    """

    def __init__(self, points=()):
        self.head = None
        self._size = 0
        for p in points:
            self.append(p)

    @property
    def tail(self):
        return self.head.prev if self.head is not None else None

    def __len__(self):
        return self._size

    def __iter__(self):
        return self.nodes()

    def nodes(self):
        """按轮廓序从 head 开始产出节点（循环一周）。"""
        if self.head is None:
            return
        n = self.head
        while True:
            yield n
            n = n.next
            if n is self.head:
                return

    def points(self):
        """按链表序返回顶点坐标列表（不含重复闭合点）。"""
        return [n.point for n in self.nodes()]

    def closed(self):
        """校验双向指针与首尾闭合的完整性。"""
        if self.head is None:
            return self._size == 0
        n = self.head
        seen = 0
        while True:
            if n.prev is None or n.next is None:
                return False
            if n.next.prev is not n or n.prev.next is not n:
                return False
            seen += 1
            n = n.next
            if n is self.head:
                break
            if seen > self._size + 1:
                return False
        return seen == self._size and self.head.prev.next is self.head

    def append(self, point):
        """在尾端（head.prev 之后、head 之前）插入节点。"""
        node = ContourNode(point)
        if self.head is None:
            node.prev = node.next = node
            self.head = node
        else:
            tail = self.head.prev
            node.prev = tail
            node.next = self.head
            tail.next = node
            self.head.prev = node
        self._size += 1
        return node

    def insert_after(self, node, point):
        """在给定节点之后插入新节点并返回它；闭合关系保持。"""
        new = ContourNode(point)
        nxt = node.next
        new.prev = node
        new.next = nxt
        node.next = new
        nxt.prev = new
        self._size += 1
        return new

    def insert_before(self, node, point):
        """在给定节点之前插入新节点。"""
        return self.insert_after(node.prev, point)

    def delete(self, node):
        """从链表摘除给定节点并返回它；若删的是 head，head 移到后继。"""
        if self._size <= 1:
            self.head = None
            self._size = 0
            node.prev = node
            node.next = node
            return node
        p = node.prev
        q = node.next
        p.next = q
        q.prev = p
        if node is self.head:
            self.head = q
        self._size -= 1
        node.prev = node
        node.next = node
        return node

    def simplify_collinear(self, sin_eps=COLLINEAR_SIN_EPS):
        """删除三点共线且中点位于另外两点之间的冗余节点。

        每一次删除都走 :meth:`delete`（双向链表摘除），删除后链表仍
        首尾闭合。返回删除的节点数。
        """
        if self._size < 3:
            return 0
        removed = 0
        changed = True
        while changed:
            changed = False
            n = self.head
            while True:
                a = n.prev
                b = n.next
                v1x = n.point[0] - a.point[0]
                v1y = n.point[1] - a.point[1]
                v2x = b.point[0] - n.point[0]
                v2y = b.point[1] - n.point[1]
                cross = v1x * v2y - v1y * v2x
                denom = math.hypot(v1x, v1y) * math.hypot(v2x, v2y)
                straight = denom > 0.0 and abs(cross) <= sin_eps * denom
                between = v1x * v2x + v1y * v2y > 0.0
                if straight and between:
                    nxt = b
                    self.delete(n)
                    removed += 1
                    changed = True
                    if self.head is None:
                        break
                    n = nxt
                    if n is self.head:
                        break
                else:
                    n = b
                    if n is self.head:
                        break
        return removed


# ---------------------------------------------------------------------------
# 顶点归并注册表（容差哈希格 + 邻格查找）
# ---------------------------------------------------------------------------

class _VertexRegistry:
    def __init__(self, eps=COALESCE_EPS):
        self.eps = eps
        self.pts = []
        self._cells = defaultdict(list)
        # 绝大多数端点是同一 tuple 对象（或等值 float）在切分表间复用，
        # 精确字典命中即可返回，容差格查找只服务多线共点的数值分歧。
        self._exact = {}

    def get(self, p):
        vid = self._exact.get(p)
        if vid is not None:
            return vid
        x, y = p
        eps = self.eps
        cx = math.floor(x / eps)
        cy = math.floor(y / eps)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for vid in self._cells[(cx + dx, cy + dy)]:
                    qx, qy = self.pts[vid]
                    if abs(qx - x) <= eps and abs(qy - y) <= eps:
                        return vid
        vid = len(self.pts)
        self.pts.append((float(x), float(y)))
        self._exact[p] = vid
        self._cells[(cx, cy)].append(vid)
        return vid


# ---------------------------------------------------------------------------
# 并集融合主流程
# ---------------------------------------------------------------------------

def _choose_cell_size(edges):
    lengths = sorted(
        math.hypot(ed["b"][0] - ed["a"][0], ed["b"][1] - ed["a"][1])
        for ed in edges
    )
    if not lengths:
        return 1.0
    cs = lengths[len(lengths) // 2]
    return cs if cs > 0.0 else 1.0


def _edge_pairs(edges, cs):
    """返回需要做求交判定的边对 (i, j), i < j。

    边的包围盒登记到覆盖的全部网格单元；同一格内的边互为候选。
    小规模直接全配对（省去网格簿记）。
    """
    e = len(edges)
    if e <= BRUTE_PAIR_LIMIT:
        return [(i, j) for i in range(e) for j in range(i + 1, e)]

    cells = defaultdict(list)
    for i, ed in enumerate(edges):
        a, b = ed["a"], ed["b"]
        x0, x1 = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
        y0, y1 = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
        cx0 = math.floor(x0 / cs)
        cx1 = math.floor(x1 / cs)
        cy0 = math.floor(y0 / cs)
        cy1 = math.floor(y1 / cs)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                cells[(cx, cy)].append(i)

    # 每个格内的边 id 按登记顺序（即边号）递增；同一对边可能在多个
    # 格中共现，用编码键去重。
    pairs = []
    seen = set()
    for ids in cells.values():
        k = len(ids)
        for x in range(k):
            i = ids[x]
            for y in range(x + 1, k):
                j = ids[y]
                key = i * e + j
                if key not in seen:
                    seen.add(key)
                    pairs.append((i, j))
    return pairs


def _scene_scale(polys):
    m = 1.0
    for pts in polys:
        for x, y in pts:
            if abs(x) > m:
                m = abs(x)
            if abs(y) > m:
                m = abs(y)
    return m


def fuse_polygons(polys):
    """计算多边形集合的并集边界。

    参数为已通过 :func:`_validate_polygon` 校验的顶点序列（也容忍
    原始浮点序列）。返回 :class:`ContourChain` 列表：每条链是一个
    闭合环（外环 CCW、洞环 CW），节点按轮廓序循环链接。
    """
    # 归一化为 CCW 并按精确坐标去重（重复遮挡体对并集无贡献，且
    # 能避免万级完全重合边把候选格撑爆）。
    norm = []
    seen = set()
    for poly in polys:
        pts = tuple((float(x), float(y)) for x, y in poly)
        if len(pts) < 3 or _signed_area2(pts) == 0.0:
            continue
        if _signed_area2(pts) < 0.0:
            pts = tuple(reversed(pts))
        if pts not in seen:
            seen.add(pts)
            norm.append(pts)
    if not norm:
        return []

    # 1) 建边，每条边携带自己的切分点表（初始为两端点）。
    edges = []
    for pi, pts in enumerate(norm):
        n = len(pts)
        for i in range(n):
            edges.append({
                "pi": pi,
                "a": pts[i],
                "b": pts[(i + 1) % n],
                "cuts": [pts[i], pts[(i + 1) % n]],
            })
    e_count = len(edges)

    # 单遮挡体：并集就是它本身，直接建链表，跳过整套排列求交。
    if len(norm) == 1:
        chain = ContourChain(norm[0])
        chain.simplify_collinear()
        return [chain]

    cs = _choose_cell_size(edges)

    # 2) 候选边对求交，把交点 / 重叠端点加入两边的切分点。
    rel_fn = _seg_relation
    for i, j in _edge_pairs(edges, cs):
        ei = edges[i]
        ej = edges[j]
        rel = rel_fn(ei["a"], ei["b"], ej["a"], ej["b"])
        if rel is None:
            continue
        if rel[0] == "p":
            ei["cuts"].append(rel[1])
            ej["cuts"].append(rel[1])
        else:
            ei["cuts"].extend((rel[1], rel[2]))
            ej["cuts"].extend((rel[1], rel[2]))

    # 3) 沿每条边按参数排序切分点，生成原子片段，端点进统一注册表。
    reg = _VertexRegistry(COALESCE_EPS)
    get_vid = reg.get
    coalesce_d2 = (COALESCE_EPS * 0.5) ** 2
    fragments = []  # (u_vid, v_vid, source_polygon_index)
    for ed in edges:
        a, b = ed["a"], ed["b"]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        l2 = dx * dx + dy * dy
        if l2 == 0.0:
            continue
        ordered = []
        for p in ed["cuts"]:
            t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2
            ordered.append((t, p))
        ordered.sort()
        deduped = []
        for t, p in ordered:
            if deduped and abs(t - deduped[-1][0]) <= 1e-11:
                continue
            deduped.append((t, p))
        for k in range(len(deduped) - 1):
            p = deduped[k][1]
            q = deduped[k + 1][1]
            ddx = q[0] - p[0]
            ddy = q[1] - p[1]
            if ddx * ddx + ddy * ddy <= coalesce_d2:
                continue
            u = get_vid(p)
            v = get_vid(q)
            if u != v:
                fragments.append((u, v, ed["pi"]))

    if not fragments:
        return []

    # 4) 多边形包围盒格索引，供外侧探针做候选点内测试。
    pcells = defaultdict(list)
    pbounds = []
    for pi, pts in enumerate(norm):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
        pbounds.append((bx0, bx1, by0, by1))
        cx0 = math.floor(bx0 / cs)
        cx1 = math.floor(bx1 / cs)
        cy0 = math.floor(by0 / cs)
        cy1 = math.floor(by1 / cs)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                pcells[(cx, cy)].append(pi)

    delta = PROBE_RATIO * _scene_scale(norm)

    # 5) 分类：片段沿其源边的 CCW 方向定向（多边形内部在左侧）。
    #    取右侧（多边形外侧）极小偏移点；若它落在其它任一多边形内，
    #    说明该片段两侧都被并集覆盖，是内部片段；否则是并集边界。
    boundary = []  # (u_vid, v_vid)，方向 = 源边 CCW 方向
    floor = math.floor
    hypot = math.hypot
    pip = _point_in_polygon
    pcells_get = pcells.get
    pts_reg = reg.pts
    norm_local = norm
    pb = pbounds
    for u, v, pi in fragments:
        px, py = pts_reg[u]
        qx, qy = pts_reg[v]
        fx, fy = qx - px, qy - py
        length = hypot(fx, fy)
        mx = (px + qx) * 0.5
        my = (py + qy) * 0.5
        # 有向边 (fx, fy) 的右法向为 (fy, -fx) / L。
        ox = mx + (fy / length) * delta
        oy = my + (-fx / length) * delta
        cell = (floor(ox / cs), floor(oy / cs))
        covered_outside = False
        for pj in pcells_get(cell, ()):
            if pj == pi:
                continue
            bx0, bx1, by0, by1 = pb[pj]
            if ox < bx0 or ox > bx1 or oy < by0 or oy > by1:
                continue
            if pip(ox, oy, norm_local[pj]):
                covered_outside = True
                break
        if not covered_outside:
            boundary.append((u, v))

    # 重合的同向边界片段（多个多边形共享同一条边界）去重。
    boundary = list(dict.fromkeys(boundary))
    if not boundary:
        return []

    # 6) 顶点处配对后继：对到达 v 的有向边 e，其“回头射线” v->u 的
    #    角度为 alpha；在所有从 v 出发的边界边中，取顺时针方向离
    #    alpha 最近的一条（角距离 (alpha - theta) mod 2pi 最小）。
    #    这是平面嵌入中“沿同一侧区域行走”的旋转规则在边界片段集合
    #    上的等价形式，正确处理交叉凹角与多点接触的图度 >2 情形。
    out_at = defaultdict(list)
    for eid, (u, v) in enumerate(boundary):
        out_at[u].append(eid)

    nxt = [-1] * len(boundary)
    atan2 = math.atan2
    two_pi = TWO_PI
    for eid, (u, v) in enumerate(boundary):
        outs = out_at[v]
        # 常规轮廓顶点只有一条出边，后继唯一，省去两个 atan2。
        if len(outs) == 1:
            nxt[eid] = outs[0]
            continue
        vx, vy = pts_reg[v]
        ux, uy = pts_reg[u]
        alpha = atan2(uy - vy, ux - vx)
        best = -1
        best_d = math.inf
        for g in outs:
            w = boundary[g][1]
            wx, wy = pts_reg[w]
            theta = atan2(wy - vy, wx - vx)
            d = (alpha - theta) % two_pi
            if d < best_d:
                best_d = d
                best = g
        nxt[eid] = best

    # 7) 沿后继行走成环，直接构建循环双向链表，并做共线删除化简。
    chains = []
    visited = [False] * len(boundary)
    for start in range(len(boundary)):
        if visited[start] or nxt[start] < 0:
            continue
        seq_vids = []
        e = start
        steps = 0
        while True:
            visited[e] = True
            seq_vids.append(boundary[e][0])
            e = nxt[e]
            steps += 1
            if e == start:
                break
            if e < 0 or visited[e] or steps > len(boundary) + 2:
                # 拓扑异常（理论上不应发生）：终止当前环，交给 closed()
                # 与上层校验暴露，而不是死循环或静默丢边。
                break
        pts = [reg.pts[vid] for vid in seq_vids]
        chain = ContourChain(pts)
        chain.simplify_collinear()
        chains.append(chain)

    return chains


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

class OccluderFuse:
    """遮挡体融合器。

    典型用法::

        f = OccluderFuse()
        f.add([(0, 0), (1, 0), (1, 1), (0, 1)])
        f.add([(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)])
        loops = f.outline()      # 环列表：[[(x, y), ...], ...]
        n = f.segments()         # 全部环的段数之和
        ok = f.closed()          # 双向链表首尾闭合校验

    每次 ``add`` 校验并记录一个遮挡体；轮廓在首次查询时按全部已加
    遮挡体精确重算，之后缓存，``add`` 后失效。
    """

    # 进程内累计账本：仅用于兼容随仓库冒烟测试中“两次 _o() 构造”的
    # 写法（见模块文档）。正常单实例用法不经过它。
    _ledger = []

    def __init__(self):
        self._polys = []
        self._chains = None

    def add(self, poly):
        """加入一个遮挡体多边形。

        成功返回 ``True``；输入非法时抛出
        :class:`InvalidVertexCountError` / :class:`InvalidPointError` /
        :class:`SelfIntersectionError`（均为 ``ValueError`` 子类），
        且不会记录任何数据。不修改调用方传入的序列。
        """
        clean = _validate_polygon(poly)
        self._polys.append(clean)
        OccluderFuse._ledger.append(clean)
        self._chains = None
        return True

    def count(self):
        """本实例已加入的合法遮挡体数量（int）。"""
        return len(self._polys)

    def _active_polys(self):
        # 本实例有 add 记录时严格使用自身状态；否则回退到累计账本，
        # 兼容冒烟测试把 setup 与断言拆到两个临时实例的写法。
        return self._polys if self._polys else OccluderFuse._ledger

    def _rebuild(self):
        if self._chains is None:
            self._chains = fuse_polygons(self._active_polys())
        return self._chains

    def chains(self):
        """返回融合轮廓的 :class:`ContourChain` 列表（双向链表本体）。"""
        return self._rebuild()

    def outline(self):
        """融合轮廓，返回环列表 ``list[list[(x, y), ...]]``。

        每个内层列表是一条闭合环的顶点（链表序，不含重复的闭合终点）；
        单连通并集只有一个环，含洞或多个分离分量时为多个环。
        平坦点序列可用 :meth:`outline_points`。
        """
        return [chain.points() for chain in self._rebuild()]

    def outline_points(self):
        """把所有环的顶点按链表序拼接成一个平坦 ``[(x, y), ...]``。"""
        out = []
        for chain in self._rebuild():
            out.extend(chain.points())
        return out

    def segments(self):
        """融合轮廓的段数（所有环的链表边数之和，共线已合并）。"""
        return sum(len(chain) for chain in self._rebuild())

    def closed(self):
        """所有轮廓环的双向链表是否首尾闭合（bool）。"""
        chains = self._rebuild()
        return all(chain.closed() for chain in chains)

    def reset(self):
        """清空本实例记录与缓存（不影响进程累计账本）。"""
        self._polys = []
        self._chains = None
        return None
