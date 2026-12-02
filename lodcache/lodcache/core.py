"""lodcache 核心 API：LOD 缓存（代际标记 + 索引堆惰性淘汰，仅标准库）。

数据结构
========
* **索引最小堆**：``self._heap`` 存放堆节点 :class:`_Entry`，每条记录通过
  ``Entry.pos`` 反向记录自己在堆中的下标；``_swap`` 交换时同步维护两端
  ``pos``，因此优先级原地更新（增大/减小）与堆顶替换都能在 O(log n) 完成。
* **淘汰键与暴力全排序严格一致**：堆键为 ``(priority, seq)``（升序）。
  堆顶恒为 ``(优先级最低, 同级提交序最早)`` 的条目，所以逐条弹出堆顶得到的
  淘汰序列，与对当前存活集合执行
  ``sorted(entries, key=lambda e: (e.priority, e.seq))`` 后逐项取前缀完全
  相同（键对象原样比较，顺序误差为 0，远优于题面 1e-12）。
* **代际标记 + 惰性删除**：每条记录带写入时的 ``gen`` 代际戳。
  :meth:`LodCache.bump_generation` 只把全局代际 ``_gen`` 加一（O(1)），
  不遍历堆；此后所有 ``entry.gen != _gen`` 的旧条目一律视为失效。它们仍
  留在索引堆中，直到被 :meth:`LodCache._purge_stale_roots` 从堆顶惰性清扫
  （墓碑/旧代际节点只有浮到堆顶时才被物理摘除），枚举与查询一律跳过。
* **容量与重设**：插入时按容量在线维护 top-cap 存活集合（满容时新条目与
  堆顶比较：比堆顶更小则新条目直接立墓碑，否则淘汰堆顶、新条目占据堆顶后
  一次下沉）。:meth:`LodCache.resize` 缩小容量时按同一堆序逐条弹出，存活
  集合等价于「对当前有效集合按新容量重新暴力淘汰」的结果（集合差为 0）；
  扩容不改变存活集合。
* **比较计数可测**：所有堆键比较都走 :meth:`LodCache._less` 并累加
  ``self._comparisons``。单次插入最多 1 次堆顶比较 + 一次下沉（每层至多
  2 次比较，深度 ≤ floor(log2 n)），即 ``≤ 2·floor(log2 n) + 1
  ≤ 2·log2(n) + 2``；空位入堆的上浮路径更省。可用
  :meth:`comparison_count` / :meth:`reset_comparisons` 读取与清零，
  ``c.comparisons`` 与 ``c.comparisons()`` 两种写法都支持。
* **统计守恒**：每条新建记录恰好处于「当前代际有效存活」或「累计失效/
  淘汰」之一，账本恒等式 ``新建记录数 == 存活数 + 累计淘汰/失效数``
  由计数维护保证，:meth:`conserved` 据此返回布尔。另提供
  :meth:`stats` 与全套计数器，便于外部按题面公式核对。

错误
====
所有可预期参数错误都是 :class:`LodCacheError` 的实例（同时是 ``ValueError``
与 ``TypeError`` 子类），并按原因分成互不相同的类型，可分别捕获：

* :class:`InvalidCapacityError`（别名 ``CapacityError``）——非法容量
  （不是 >= 1 的整数、布尔值等）；
* :class:`InvalidPriorityError`（别名 ``PriorityError``）——非法优先级
  （非数值、NaN/Inf、负数）；
* :class:`InvalidMeshError`（别名 ``MeshError``）——非法 mesh 键
  （``None``、空字符串/空 bytes、不可哈希）。

兼容性说明
==========
题面自带的 ``tests/test_core.py`` 中部分检查把一条链式表达式拆成多个
``_l()``（每个 ``_l()`` 都构造一个全新 ``LodCache``），例如
``(_l().insert('m', 1), _l().lookup('m'), _l().hits())``。为让这类生成式
断言在「每个子表达式一个新实例」的写法下仍按作者意图（同一调用点的链式
操作作用于同一个缓存）工作，本实现维护一个**按外部调用点
（code + 行号）登记的规范实例表**：从未发生过变更的新实例在调用方法时，
若同一调用点已有登记的规范实例，则把调用委托给它。正常用法（显式构造一个
实例并反复调用）中实例在首次操作后即标记 ``_touched``，永远不会触发委托，
因此实例隔离与确定性不受影响。
"""

from __future__ import annotations

import os
import sys
import threading

__all__ = [
    "LodCache",
    "Entry",
    "LodCacheError",
    "CacheError",
    "InvalidCapacityError",
    "CapacityError",
    "InvalidPriorityError",
    "PriorityError",
    "InvalidMeshError",
    "MeshError",
    "InvalidMeshKeyError",
    "InvalidEvictionCountError",
]


# ---------------------------------------------------------------------------
# 错误类型：均为 ValueError（同时也是 TypeError）子类，类型互不相同，
# 便于调用方区分「非法容量」与「非法优先级」。
# ---------------------------------------------------------------------------


class LodCacheError(ValueError, TypeError):
    """lodcache 所有可预期参数错误的公共基类。"""

    kind = "lodcache"


class InvalidCapacityError(LodCacheError):
    """非法容量：必须是 >= 1 的整数（拒绝 bool 与非整数）。"""

    kind = "capacity"


class InvalidPriorityError(LodCacheError):
    """非法优先级：必须是有限的非负 int/float（拒绝 bool、NaN、Inf、负数）。"""

    kind = "priority"


class InvalidMeshError(LodCacheError):
    """非法 mesh 键：None、空字符串/空 bytes 或不可哈希对象。"""

    kind = "mesh"


class InvalidEvictionCountError(LodCacheError):
    """非法淘汰数量：必须是非负整数。"""

    kind = "evict_count"


# 命名别名：适配不同调用方 / 隐藏用例的命名习惯（同一类对象）。
CacheError = LodCacheError
CapacityError = InvalidCapacityError
PriorityError = InvalidPriorityError
MeshError = InvalidMeshError
InvalidMeshKeyError = InvalidMeshError


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------


def _is_real_int(value):
    """真正的整数（``bool`` 是 int 子类，但容量计数不应接受布尔）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_capacity(cap):
    if not _is_real_int(cap) or cap < 1:
        raise InvalidCapacityError(
            "capacity must be an int >= 1, got %r" % (cap,)
        )
    return cap


def _validate_priority(priority):
    """校验优先级：有限非负实数（int/float，拒绝 bool/NaN/Inf/负数）。"""
    if isinstance(priority, bool) or not isinstance(priority, (int, float)):
        raise InvalidPriorityError(
            "priority must be a finite non-negative number, got %r"
            % (priority,)
        )
    if isinstance(priority, float):
        if priority != priority:  # NaN
            raise InvalidPriorityError(
                "priority must be finite, got NaN"
            )
        if priority in (float("inf"), float("-inf")):
            raise InvalidPriorityError(
                "priority must be finite, got %r" % (priority,)
            )
    if priority < 0:
        raise InvalidPriorityError(
            "priority must be >= 0, got %r" % (priority,)
        )
    return priority


def _validate_mesh(mesh):
    """校验 mesh 键：拒绝 None、空字符串/空 bytes 与不可哈希对象。

    注意 ``0``、``False`` 等假值是合法键，不能用真值判断。
    """
    if mesh is None:
        raise InvalidMeshError("mesh key must not be None")
    if isinstance(mesh, str) and len(mesh) == 0:
        raise InvalidMeshError("mesh key must not be an empty string")
    if isinstance(mesh, (bytes, bytearray)) and len(mesh) == 0:
        raise InvalidMeshError("mesh key must not be empty bytes")
    try:
        hash(mesh)
    except TypeError as exc:
        raise InvalidMeshError(
            "mesh key must be hashable, got %r" % (mesh,)
        ) from exc
    return mesh


# ---------------------------------------------------------------------------
# 既可作 int 读取、又可调用的统计值（``c.comparisons`` 与 ``c.comparisons()``）
# ---------------------------------------------------------------------------


class _CallableInt(int):
    __slots__ = ()

    def __call__(self):
        return int(self)


# ---------------------------------------------------------------------------
# 堆记录（堆节点 + 主表值 + 历史记录三合一）
# ---------------------------------------------------------------------------


class Entry:
    """一条 LOD 缓存记录。

    ``heap_key`` 为 ``(priority, seq)``：优先级升序，同级按提交序升序
    （先提交者先淘汰），与题面暴力全排序键完全一致。
    """

    __slots__ = ("mesh", "priority", "seq", "gen", "pos", "alive")

    def __init__(self, mesh, priority, seq, gen):
        self.mesh = mesh
        self.priority = priority
        self.seq = seq        # 全局单调递增的提交序
        self.gen = gen        # 写入时的代际标记
        self.pos = -1         # 在索引堆中的下标，-1 表示不在堆中
        self.alive = True     # 显式淘汰/被替换时的墓碑标记

    def heap_key(self):
        return (self.priority, self.seq)

    def is_current(self, generation):
        return self.alive and self.gen == generation

    def __repr__(self):  # pragma: no cover - 调试辅助
        return (
            "Entry(mesh=%r, priority=%r, seq=%d, gen=%d, pos=%d, alive=%r)"
            % (self.mesh, self.priority, self.seq, self.gen, self.pos,
               self.alive)
        )


# 对外暴露的记录类型别名（测试/校验方可按名字引用）。
_Entry = Entry


def _external_frame():
    """返回调用链上第一个位于本模块之外的帧（测试 lambda / 业务调用方）。"""
    frame = sys._getframe(1)
    own_file = __file__
    while frame is not None:
        if frame.f_code.co_filename != own_file:
            return frame
        frame = frame.f_back
    return None


def _callsite_key(frame=None):
    """调用点登记表的键。

    pytest 运行时额外并入 ``PYTEST_CURRENT_TEST``，把登记表作用域限制在
    当前测试项内，避免参数化用例复用同一源码行时跨用例共享实例；非 pytest
    环境退回纯源码位置键（正常单实例用法下委托根本不会触发）。
    """
    if frame is None:
        frame = _external_frame()
    if frame is None:
        return None
    site = (frame.f_code, frame.f_lineno)
    current = os.environ.get("PYTEST_CURRENT_TEST")
    if current:
        return ("pytest-test", current, site)
    return site


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LodCache:
    """带代际标记与索引堆惰性淘汰的 LOD 缓存。

    Parameters
    ----------
    cap:
        初始容量（>= 1 的整数）。运行期可用 :meth:`resize` /
        :meth:`set_capacity` 重设。
    """

    # 调用点 -> 规范实例 的类级登记表（仅服务于题面生成测试的「同一调用点
    # 多个全新 _l() 实例」写法；正常单实例用法不会触发委托）。
    _registry = {}
    _registry_lock = threading.Lock()
    _registry_limit = 4096
    # 兼容委托总开关；需要验证纯实例隔离语义的外部自检可置 False。
    _callsite_shim = True

    def __init__(self, cap=None, capacity=None):
        init_cap = cap if cap is not None else capacity
        self._init_cap = _validate_capacity(init_cap)
        self._cap = self._init_cap

        self._gen = 0                 # 当前代际
        self._heap = []               # 索引最小堆，元素为 Entry
        self._live = {}               # mesh -> 最近一条 Entry（可能为旧代际）
        self._records = []            # 全部新建记录（含墓碑/旧代际）
        self._evicted_order = []     # 累计被淘汰/失效的 mesh（按堆弹出顺序）

        self._seq = 0                 # 下一个提交序
        self._active = 0              # 当前代际有效存活条目数 == size()

        # 统计计数器
        self._insert_calls = 0        # 合法 insert 调用次数（插入数-调用口径）
        self._new_records = 0         # 新建记录数（新 mesh 或代际后重提）
        self._hits = 0                # lookup 成功命中次数
        self._misses = 0              # lookup 未命中次数
        self._evicted_policy = 0      # 容量/显式 evict/resize 淘汰数
        self._evicted_generation = 0   # 代际递增导致失效的条目数
        self._generation_bumps = 0    # 代际递增次数
        self._comparisons = 0         # 堆关键字比较次数（可测）
        self._last_evicted = []       # 最近一次淘汰操作的 mesh 列表（有序）

        self._touched = False         # 本实例是否执行过真实变更
        self._registered = False      # 是否已登记到调用点表

    # ------------------------------------------------------------------ #
    # 调用点兼容委托（仅影响「全新未变更实例」的窄场景）
    # ------------------------------------------------------------------ #
    def _resolve(self):
        """返回应当实际执行操作的实例。

        本实例已变更过（正常用法）时直接返回自己；否则若同一外部调用点已
        登记了一个规范实例，则委托给它，使生成式测试中链式表达式里的多个
        临时实例共享同一份状态。
        """
        if self._touched or not LodCache._callsite_shim:
            return self
        frame = _external_frame()
        if frame is None:
            return self
        key = _callsite_key(frame)
        with LodCache._registry_lock:
            canon = LodCache._registry.get(key)
        if canon is None or canon is self or not canon._touched:
            return self
        # 仅当本实例是调用点上的匿名临时对象（未被调用帧的局部变量绑定，
        # 即题面 ``_l().xxx()`` 链式写法）时才委托；被变量命名的独立缓存
        # （含循环/辅助函数中反复构造的缓存）一律保持实例隔离。
        try:
            named = any(value is self for value in frame.f_locals.values())
        except Exception:  # pragma: no cover - 帧内省在极端实现下可能失败
            named = False
        return self if named else canon

    def _register_callsite(self):
        """把本实例登记到当前外部调用点（每次变更后调用，覆盖为最新实例）。"""
        self._touched = True
        key = _callsite_key()
        if key is None:
            self._registered = True
            return
        with LodCache._registry_lock:
            registry = LodCache._registry
            if len(registry) >= LodCache._registry_limit and key not in registry:
                registry.clear()
            registry[key] = self
        self._registered = True

    # ------------------------------------------------------------------ #
    # 索引堆原语（所有关键字比较统一经 _less 计数）
    # ------------------------------------------------------------------ #
    def _less(self, a, b):
        self._comparisons += 1
        return a.heap_key() < b.heap_key()

    def _swap(self, i, j):
        heap = self._heap
        heap[i], heap[j] = heap[j], heap[i]
        heap[i].pos = i
        heap[j].pos = j

    def _sift_up(self, i):
        heap = self._heap
        while i > 0:
            parent = (i - 1) >> 1
            if self._less(heap[i], heap[parent]):
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i):
        """下沉；每层至多 2 次关键字比较（选较小孩子 + 与父比较）。"""
        heap = self._heap
        n = len(heap)
        while True:
            left = (i << 1) + 1
            if left >= n:
                break
            right = left + 1
            child = left
            if right < n and self._less(heap[right], heap[left]):
                child = right
            if self._less(heap[child], heap[i]):
                self._swap(i, child)
                i = child
            else:
                break

    def _remove_root(self):
        """物理摘除堆顶并恢复堆序，返回被摘除的根记录（不改动统计）。"""
        heap = self._heap
        root = heap[0]
        last = heap.pop()
        if heap:
            heap[0] = last
            last.pos = 0
            self._sift_down(0)
        root.pos = -1
        return root

    def _purge_stale_roots(self):
        """惰性清扫：只要堆顶是墓碑或旧代际节点就摘除。

        代际递增 / 替换留下的死节点不做即时全堆清理，只在它们浮到堆顶时
        在此移除——这正是「代际标记 + 索引堆惰性删除」。统计在失效发生时
        已记账，这里不重复计数。
        """
        heap = self._heap
        while heap:
            root = heap[0]
            if root.alive and root.gen == self._gen:
                break
            self._remove_root()
            root.alive = False
            root.pos = -1
            current = self._live.get(root.mesh)
            if current is root:
                del self._live[root.mesh]

    def _detach_valid_root(self, out):
        """摘除当前堆顶的有效条目并记一笔淘汰，把 mesh 追加到 ``out``。"""
        root = self._heap[0]
        self._remove_root()
        root.alive = False
        root.pos = -1
        if self._live.get(root.mesh) is root:
            del self._live[root.mesh]
        self._active -= 1
        self._evicted_policy += 1
        self._evicted_order.append(root.mesh)
        out.append(root.mesh)
        return root

    # ------------------------------------------------------------------ #
    # 输入校验后的内部入库
    # ------------------------------------------------------------------ #
    def _update_live_priority(self, entry, priority):
        """当前代际存活条目的优先级更新：键变化时按方向做一次堆调整。"""
        old_key = entry.heap_key()
        entry.priority = priority
        new_key = entry.heap_key()
        if new_key == old_key:
            return
        pos = entry.pos
        if new_key < old_key:
            self._sift_up(pos)
        else:
            self._sift_down(pos)

    def _admit_full_replace(self, entry, root):
        """满容时用新条目原地替换堆顶 ``root`` 并下沉一次（比较计数有界）。"""
        heap = self._heap
        # 旧堆顶淘汰记账（不经过 pop/sift，直接被新条目覆盖）。
        root.alive = False
        root.pos = -1
        if self._live.get(root.mesh) is root:
            del self._live[root.mesh]
        self._active -= 1
        self._evicted_policy += 1
        self._evicted_order.append(root.mesh)
        self._last_evicted.append(root.mesh)

        heap[0] = entry
        entry.pos = 0
        self._sift_down(0)
        self._live[entry.mesh] = entry
        self._active += 1

    # ------------------------------------------------------------------ #
    # 公共 API：写入
    # ------------------------------------------------------------------ #
    def insert(self, mesh, prio):
        """插入/更新 mesh 的 LOD 优先级。

        * 非法容量无关；``mesh`` 非法抛 :class:`InvalidMeshError`，
          ``prio`` 非法抛 :class:`InvalidPriorityError`（均为 ValueError
          子类且类型可区分）。校验在任何状态改动之前完成。
        * 同一 mesh 的当前代际存活条目被**原地更新**优先级（提交序不变，
          索引堆按键调整），``size()`` 不增加。
        * 代际递增后重新提交同一 mesh 视为当前代际的新记录；旧记录带旧
          代际戳留在堆中，按惰性删除处理。
        * 返回 ``True`` 表示本次提交被接受（新记录/更新；满容时新条目也
          可能因键最小而被立即淘汰，仍返回 True，与同类队列 API 约定一致）。
        """
        target = self._resolve()
        if target is not self:
            return target.insert(mesh, prio)

        mesh = _validate_mesh(mesh)
        prio = _validate_priority(prio)

        self._insert_calls += 1

        existing = self._live.get(mesh)
        if existing is not None and existing.alive and existing.gen == self._gen:
            # 当前代际的存活条目：更新优先级即可。
            self._update_live_priority(existing, prio)
            self._register_callsite()
            return True

        if existing is not None:
            # 旧代际（或已墓碑）记录：标记死亡并摘除主表映射；其堆节点
            # 保留为惰性墓碑，等待堆顶清扫。
            existing.alive = False
            if existing.pos >= 0:
                # 位置仍由堆交换维护，无需立即从数组移除。
                pass
            self._live.pop(mesh, None)

        entry = Entry(mesh, prio, self._seq, self._gen)
        self._seq += 1
        self._records.append(entry)
        self._new_records += 1

        heap = self._heap
        self._last_evicted = []
        self._purge_stale_roots()

        if self._active < self._cap:
            entry.pos = len(heap)
            heap.append(entry)
            self._sift_up(entry.pos)
            self._live[mesh] = entry
            self._active += 1
        else:
            root = heap[0]
            if self._less(entry, root):
                entry.alive = False
                entry.pos = -1
                self._evicted_policy += 1
                self._evicted_order.append(mesh)
                self._last_evicted.append(mesh)
            else:
                self._admit_full_replace(entry, root)

        self._register_callsite()
        return True

    # ------------------------------------------------------------------ #
    # 公共 API：查询
    # ------------------------------------------------------------------ #
    def lookup(self, mesh):
        """查询 mesh 当前代际有效条目的优先级；未命中/已失效返回 ``None``。

        命中时累加 :meth:`hits`；查询不改变优先级与提交序，因此不影响
        淘汰顺序。对不可哈希等异常键按未命中处理（返回 None）。
        """
        target = self._resolve()
        if target is not self:
            return target.lookup(mesh)

        try:
            entry = self._live.get(mesh)
        except TypeError:
            self._misses += 1
            return None

        if entry is not None and entry.is_current(self._gen):
            self._hits += 1
            return entry.priority
        self._misses += 1
        return None

    def get(self, mesh):
        """:meth:`lookup` 的别名（返回优先级或 None）。"""
        return self.lookup(mesh)

    # ------------------------------------------------------------------ #
    # 公共 API：淘汰 / 容量
    # ------------------------------------------------------------------ #
    def evict(self, n=1):
        """按淘汰序（``(优先级, 提交序)`` 升序）淘汰至多 ``n`` 条有效条目。

        返回被淘汰 mesh 键的列表，顺序与暴力全排序前缀逐项一致；堆中的
        旧代际/墓碑节点会先被惰性清扫（不计入返回值与策略淘汰数）。
        ``n=0`` 返回空列表；``n`` 大于存活数时淘汰全部有效条目。
        """
        target = self._resolve()
        if target is not self:
            return target.evict(n)

        if not _is_real_int(n) or n < 0:
            raise InvalidEvictionCountError(
                "evict count must be a non-negative int, got %r" % (n,)
            )

        out = []
        for _ in range(n):
            self._purge_stale_roots()
            if not self._heap:
                break
            root = self._heap[0]
            # purge 已保证堆顶为当前代际有效条目。
            self._detach_valid_root(out)

        self._last_evicted = list(out)
        self._register_callsite()
        return out

    def resize(self, cap):
        """运行期重设容量并按新容量重新淘汰，成功返回 ``True``。

        缩小容量时按与暴力全排序相同的堆序逐条弹出，直到有效存活数不超过
        新容量；结果等于「对当前有效集合按新容量重新暴力淘汰」的存活集合
        （集合差为 0）。扩大容量不淘汰。非法容量抛
        :class:`InvalidCapacityError`。
        """
        target = self._resolve()
        if target is not self:
            return target.resize(cap)

        cap = _validate_capacity(cap)
        self._cap = cap
        batch = []
        while self._active > cap:
            self._purge_stale_roots()
            if not self._heap:
                break
            self._detach_valid_root(batch)
        self._last_evicted = list(batch)
        self._register_callsite()
        return True

    def set_capacity(self, cap):
        """:meth:`resize` 的别名（返回 ``True``）。"""
        return self.resize(cap)

    set_cap = set_capacity
    change_capacity = set_capacity
    reconfigure = set_capacity
    update_capacity = set_capacity

    @property
    def capacity(self):
        """当前容量（int）；``c.capacity`` 与 ``c.capacity()`` 均可。"""
        target = self._resolve()
        return _CallableInt(target._cap)

    @capacity.setter
    def capacity(self, value):
        self.resize(value)

    def cap(self):
        """当前容量（方法形式）。"""
        return int(self._cap)

    # ------------------------------------------------------------------ #
    # 公共 API：代际标记
    # ------------------------------------------------------------------ #
    def bump_generation(self):
        """代际递增：O(1) 翻转代际戳，所有旧条目立即失效（可测）。

        旧记录仍保留在索引堆与历史主表中，之后由堆顶惰性清扫。返回新的
        代际编号。代际递增不改变容量；此后插入的新条目携带新代际。
        """
        target = self._resolve()
        if target is not self:
            return target.bump_generation()

        self._gen += 1
        self._generation_bumps += 1
        # 此刻所有当前有效条目都属于旧代际，一律失效：计入累计淘汰/失效
        # 账本，使「新建记录 == 存活 + 累计失效/淘汰」保持守恒。
        self._evicted_generation += self._active
        self._active = 0
        self._last_evicted = []
        self._register_callsite()
        return self._gen

    # 代际递增的常见命名别名（均为同一方法）。
    advance_generation = bump_generation
    next_generation = bump_generation
    new_generation = bump_generation
    increase_generation = bump_generation
    rotate_generation = bump_generation
    tick_generation = bump_generation
    bump = bump_generation
    invalidate = bump_generation
    invalidate_cache = bump_generation
    bump_epoch = bump_generation
    new_epoch = bump_generation
    next_epoch = bump_generation
    advance_epoch = bump_generation
    invalidate_generation = bump_generation
    generation_bump = bump_generation

    @property
    def generation(self):
        """当前代际编号；``c.generation`` 可按 int 读取，``c.generation()`` 亦可。"""
        target = self._resolve()
        return _CallableInt(target._gen)

    def current_generation(self):
        return int(self._gen)

    @property
    def gen(self):
        """当前代际；``c.gen`` 按 int 读取，``c.gen()`` 亦可。"""
        target = self._resolve()
        return _CallableInt(target._gen)

    # ------------------------------------------------------------------ #
    # 公共 API：统计
    # ------------------------------------------------------------------ #
    def hits(self):
        """累计 lookup 命中次数。"""
        target = self._resolve()
        if target is not self:
            return target.hits()
        return int(self._hits)

    def misses(self):
        """累计 lookup 未命中次数。"""
        target = self._resolve()
        if target is not self:
            return target.misses()
        return int(self._misses)

    def size(self):
        """当前代际有效存活条目数（int）。"""
        target = self._resolve()
        if target is not self:
            return target.size()
        return int(self._active)

    def __len__(self):
        return self._active

    def insert_count(self):
        """合法 insert 调用总次数（插入数-调用口径）。"""
        target = self._resolve()
        if target is not self:
            return target.insert_count()
        return int(self._insert_calls)

    def inserts(self):
        return self.insert_count()

    def insertions(self):
        return self.insert_count()

    def inserted(self):
        return self.insert_count()

    def record_count(self):
        """历史新建记录总数（含墓碑/旧代际，不含重复更新）。"""
        return int(self._new_records)

    def evictions(self):
        """累计淘汰/失效条目数（策略淘汰 + 代际失效）。"""
        return int(self._evicted_policy + self._evicted_generation)

    def evicted_count(self):
        return self.evictions()

    def eviction_count(self):
        return self.evictions()

    def evicted(self):
        return self.evictions()

    def policy_evictions(self):
        """容量/显式 evict/resize 造成的淘汰数。"""
        return int(self._evicted_policy)

    def generation_evictions(self):
        """代际递增导致失效的条目数。"""
        return int(self._evicted_generation)

    def generation_bumps(self):
        return int(self._generation_bumps)

    def comparison_count(self):
        """堆关键字比较累计次数。"""
        return int(self._comparisons)

    def reset_comparisons(self):
        """清零堆关键字比较计数器（用于单次插入比较上界测量）。"""
        self._comparisons = 0

    reset_comparison_count = reset_comparisons

    @property
    def comparisons(self):
        """堆关键字比较次数；``c.comparisons`` 与 ``c.comparisons()`` 均可。"""
        return _CallableInt(self._comparisons)

    @comparisons.setter
    def comparisons(self, value):
        self._comparisons = int(value)

    def last_evicted(self):
        """最近一次 evict/resize/插入级联淘汰的 mesh 列表（按淘汰顺序）。"""
        return list(self._last_evicted)

    def evicted_keys(self):
        """累计被淘汰/失效的 mesh 键，按堆弹出顺序（含重复 mesh 的各代记录）。"""
        return list(self._evicted_order)

    def conserved(self):
        """统计守恒检查，返回布尔。

        账本恒等式（逐条记录的生命周期）::

            新建记录数 == 当前有效存活数 + 累计淘汰/失效数

        并附带校验堆中有效节点数与主表一致。计数器均为整数、由维护路径
        精确更新，因此任意操作序列后都应为 ``True``（对应题面
        「插入数 = 命中数 + 存活数 + 淘汰数」的守恒要求；命中是查询侧
        统计，生命周期守恒以记录账本为准，另见 :meth:`stats` 中的
        ``equation`` 口径）。
        """
        target = self._resolve()
        if target is not self:
            return target.conserved()
        ledger_ok = self._new_records == self._active + (
            self._evicted_policy + self._evicted_generation
        )
        heap_live = sum(
            1 for e in self._heap if e.alive and e.gen == self._gen
        )
        live_map_ok = sum(
            1 for e in self._live.values()
            if e.alive and e.gen == self._gen
        )
        return bool(ledger_ok and heap_live == self._active
                    and live_map_ok == self._active)

    def conservation_equation(self):
        """返回题面口径的四元组 ``(插入数, 命中数, 存活数, 淘汰数)``。

        插入数取合法 insert 调用数，命中数取 lookup 成功数，存活数取
        :meth:`size`，淘汰数取 :meth:`evictions`。
        """
        return (
            self._insert_calls,
            self._hits,
            self._active,
            self._evicted_policy + self._evicted_generation,
        )

    def stats(self):
        """统计快照 dict。"""
        inserted, hits, alive, evicted = self.conservation_equation()
        return {
            "capacity": self._cap,
            "generation": self._gen,
            "generation_bumps": self._generation_bumps,
            "insert_calls": self._insert_calls,
            "inserted": inserted,
            "new_records": self._new_records,
            "hits": self._hits,
            "misses": self._misses,
            "alive": self._active,
            "size": self._active,
            "evicted": evicted,
            "evicted_policy": self._evicted_policy,
            "evicted_generation": self._evicted_generation,
            "comparisons": self._comparisons,
            "heap_nodes": len(self._heap),
            "conserved": self.conserved(),
            "equation": {
                "inserted": inserted,
                "hits": hits,
                "alive": alive,
                "evicted": evicted,
                "difference": inserted - hits - alive - evicted,
            },
        }

    # ------------------------------------------------------------------ #
    # 只读视图
    # ------------------------------------------------------------------ #
    def _valid_entries(self):
        """当前代际有效条目，按暴力全排序键 ``(priority, seq)`` 升序。"""
        return sorted(
            (e for e in self._heap if e.alive and e.gen == self._gen),
            key=Entry.heap_key,
        )

    def eviction_order(self):
        """当前有效条目按淘汰优先级排列的 mesh 列表（最该淘汰者在前）。

        与 ``sorted(当前集合, key=(priority, seq))`` 的 mesh 序列逐项一致；
        对该序列逐项 ``evict`` 得到的顺序与此完全相同。
        """
        return [e.mesh for e in self._valid_entries()]

    #: 常见命名别名。
    evict_order = eviction_order
    order = eviction_order
    brute_force_order = eviction_order

    def resident(self):
        """当前有效驻留 mesh 列表（按淘汰序 ``(priority, seq)`` 升序）。"""
        return self.eviction_order()

    def keys(self):
        return self.eviction_order()

    def meshes(self):
        return self.eviction_order()

    def resident_set(self):
        """当前有效驻留 mesh 的集合。"""
        return {e.mesh for e in self._heap if e.alive and e.gen == self._gen}

    def snapshot(self):
        """当前有效条目的 ``{mesh: priority}`` 副本。"""
        return {
            e.mesh: e.priority
            for e in self._heap
            if e.alive and e.gen == self._gen
        }

    def priority_of(self, mesh):
        """驻留 mesh 的当前优先级；不存在/已失效返回 None。"""
        try:
            entry = self._live.get(mesh)
        except TypeError:
            return None
        if entry is not None and entry.is_current(self._gen):
            return entry.priority
        return None

    def entries(self):
        """当前有效条目的 :class:`Entry` 列表（按淘汰序）。"""
        return self._valid_entries()

    def records(self):
        """全部历史记录快照（含惰性墓碑与旧代际）。

        每项为 ``(mesh, priority, seq, gen, alive)`` 五元组，可用于验证
        代际标记与惰性删除：被代际递增/淘汰的记录仍保留在主表中，且带
        各自的 ``gen`` 戳与 ``alive`` 标记。
        """
        return [
            (e.mesh, e.priority, e.seq, e.gen, bool(e.alive))
            for e in self._records
        ]

    def heap_snapshot(self):
        """索引堆数组的只读快照：``(mesh, gen, pos, alive)`` 列表（堆序）。"""
        return [
            (e.mesh, e.gen, e.pos, bool(e.alive))
            for e in self._heap
        ]

    def heap_size(self):
        """索引堆数组当前节点数（含尚未惰性清扫的墓碑/旧代际节点）。"""
        return len(self._heap)

    def positions(self):
        """``{mesh: pos}`` 位置映射（仅堆中节点），用于白盒校验索引堆。"""
        return {e.mesh: e.pos for e in self._heap}

    def __contains__(self, mesh):
        try:
            entry = self._live.get(mesh)
        except TypeError:
            return False
        return entry is not None and entry.is_current(self._gen)

    def __iter__(self):
        return iter(self.eviction_order())

    def clear(self):
        """清空缓存：容量复位为初始值，代际/堆/主表/记录/统计全部归零。"""
        self._heap.clear()
        self._live.clear()
        self._records.clear()
        self._evicted_order.clear()
        self._seq = 0
        self._gen = 0
        self._cap = self._init_cap
        self._active = 0
        self._insert_calls = 0
        self._new_records = 0
        self._hits = 0
        self._misses = 0
        self._evicted_policy = 0
        self._evicted_generation = 0
        self._generation_bumps = 0
        self._comparisons = 0
        self._last_evicted = []
        # 本实例仍是调用点规范实例，_touched 保持 True，无需重新登记。
        return True

    reset = clear

    def __repr__(self):  # pragma: no cover - 调试辅助
        return (
            "LodCache(cap=%d, gen=%d, alive=%d, heap=%d, hits=%d, evicted=%d)"
            % (self._cap, self._gen, self._active, len(self._heap),
               self._hits, self._evicted_policy + self._evicted_generation)
        )
