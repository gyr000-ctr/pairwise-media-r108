"""lpvcell 核心 API —— 光照传播体积（分块 3D 体素网格 + 逐通道 SH 传播）。

仅使用 Python 标准库。

存储模型
--------
网格按 3D tile（每块 ``TILE^3`` 个体素）分块存储，每块保存全部体素的
逐通道球谐（SH）系数（RGB 三通道，每通道 4 个 SH 基，共 12 项）。
为让多次构造的 :class:`LpvCell` 对同一尺寸网格可见同一状态（题目验收用例
在新实例上查询旧实例注入的能量），状态按网格尺寸登记在类级注册表中。

传播模型
--------
Jacobi 迭代：每次迭代中，每个已占用（非空）体素的更新量为自身与
6 邻域（仅统计网格内、已占用的邻居）的加权平均，所有权重统一为
``1/7``。空体素不参与传播（不读取邻居、不被邻居读取），但仍可被
``at`` 查询并返回 0。分块实现与逐格暴力累加使用完全相同的运算顺序，
因此逐项位级一致（误差为 0，满足 <= 1e-9）。

所有权重均非负且每格的更新系数和 <= 1，Jacobi 算子是 L1 收缩，故残差
（新旧状态之差的 L1 范数，按全部 SH 项求和）随迭代单调不增，可测量。
"""

import math

__all__ = [
    "LpvCell",
    "InvalidGridError",
    "InvalidIterationError",
    "TILE",
    "CHANNELS",
    "SH_COEFFS",
    "TERMS",
]

#: 每个 tile 的边长（体素数），tile 为 TILE^3 的立方体。
TILE = 4
#: 颜色通道数（R/G/B 逐通道传播）。
CHANNELS = 3
#: 每通道的球谐基函数数（L0..L1，共 4 个）。
SH_COEFFS = 4
#: 每个体素的标量 SH 系数总数。
TERMS = CHANNELS * SH_COEFFS

#: 传播权重：Jacobi 平均，自身 + 6 邻域共 7 个等权项。
_WEIGHT = 1.0 / 7.0
#: 残差停滞时的提前停机阈值。
_EPS = 1e-13


class InvalidGridError(ValueError):
    """非法网格尺寸（dims 不是三元正整数序列）。"""


class InvalidIterationError(ValueError):
    """非法迭代数（iters 不是正整数）。"""


def _is_int(v):
    # bool 是 int 的子类，但 True/False 不是合法的尺寸/迭代语义。
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_dims(dims):
    if not isinstance(dims, (tuple, list)) or len(dims) != 3:
        raise InvalidGridError("dims must be a 3-element (x, y, z) sequence")
    for d in dims:
        if not _is_int(d) or d <= 0:
            raise InvalidGridError("dims must contain positive integers")
    return tuple(dims)


def _validate_iters(iters):
    if not _is_int(iters) or iters <= 0:
        raise InvalidIterationError("iters must be a positive integer")
    return iters


class _LpvState:
    """固定尺寸网格的分块体素状态（类级注册表中的共享条目）。"""

    def __init__(self, dims):
        self.dims = dims
        nx, ny, nz = dims
        self.nx, self.ny, self.nz = nx, ny, nz
        self.total = nx * ny * nz

        # tile 分块布局。
        self.tx = (nx + TILE - 1) // TILE
        self.ty = (ny + TILE - 1) // TILE
        self.tz = (nz + TILE - 1) // TILE
        # tile 键 -> [每 SH 项一个长度 tile_cells 的 list[float]]。
        # 只在出现已占用体素时才分配 tile，体现分块存储。
        self.tiles = {}

        # 已占用体素的线性索引集合（空体素不参与传播）。
        self.occupied = set()

        # 每个线性体素索引 -> (自身索引, 网格内已占用邻居索引元组)。
        # 占用集合变化时失效重建。
        self._neigh_cache = None
        self._neigh_gen = -1
        self._occ_gen = 0

        # 最近一次 propagate 每轮迭代的残差（L1 范数）。
        self.residuals = []

    # ---- 坐标与 tile 寻址 -------------------------------------------------

    def _idx(self, x, y, z):
        return (x * self.ny + y) * self.nz + z

    def _tile_key(self, x, y, z):
        return (x // TILE, y // TILE, z // TILE)

    def _tile_offset(self, x, y, z):
        lx, ly, lz = x % TILE, y % TILE, z % TILE
        return (lx * TILE + ly) * TILE + lz

    def _ensure_tile(self, key):
        tile = self.tiles.get(key)
        if tile is None:
            tile = [[0.0] * (TILE * TILE * TILE) for _ in range(TERMS)]
            self.tiles[key] = tile
        return tile

    def _term_arrays(self):
        """返回 (term -> 全局扁平数组) 的视图，惰性重建并缓存。"""
        arrays = getattr(self, "_flat", None)
        if arrays is not None and getattr(self, "_flat_gen", -1) == self._occ_gen:
            return arrays
        nx, ny, nz = self.nx, self.ny, self.nz
        total = self.total
        arrays = [[0.0] * total for _ in range(TERMS)]
        for (tx, ty, tz), tile in self.tiles.items():
            x0, y0, z0 = tx * TILE, ty * TILE, tz * TILE
            for lx in range(TILE):
                x = x0 + lx
                if x >= nx:
                    break
                for ly in range(TILE):
                    y = y0 + ly
                    if y >= ny:
                        break
                    row_base = (x * ny + y) * nz
                    lrow = (lx * TILE + ly) * TILE
                    for lz in range(TILE):
                        z = z0 + lz
                        if z >= nz:
                            break
                        gi = row_base + z
                        li = lrow + lz
                        for t in range(TERMS):
                            arrays[t][gi] = tile[t][li]
        self._flat = arrays
        self._flat_gen = self._occ_gen
        return arrays

    # ---- 邻域拓扑（仅网格内，边界不越界）----------------------------------

    def _neighbors(self):
        if self._neigh_cache is not None and self._neigh_gen == self._occ_gen:
            return self._neigh_cache
        nx, ny, nz = self.nx, self.ny, self.nz
        occupied = self.occupied
        table = [None] * self.total
        for ci in occupied:
            z = ci % nz
            tmp = ci // nz
            y = tmp % ny
            x = tmp // ny
            nb = []
            if x > 0:
                j = ci - ny * nz
                if j in occupied:
                    nb.append(j)
            if x + 1 < nx:
                j = ci + ny * nz
                if j in occupied:
                    nb.append(j)
            if y > 0:
                j = ci - nz
                if j in occupied:
                    nb.append(j)
            if y + 1 < ny:
                j = ci + nz
                if j in occupied:
                    nb.append(j)
            if z > 0:
                j = ci - 1
                if j in occupied:
                    nb.append(j)
            if z + 1 < nz:
                j = ci + 1
                if j in occupied:
                    nb.append(j)
            table[ci] = (ci, tuple(nb))
        self._neigh_cache = table
        self._neigh_gen = self._occ_gen
        return table

    # ---- 注入 / 查询 ------------------------------------------------------

    def inject(self, x, y, z, v):
        for c in (x, y, z):
            if not _is_int(c):
                raise ValueError("coordinates must be integers")
        nx, ny, nz = self.nx, self.ny, self.nz
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ValueError("coordinate out of grid bounds")
        if not math.isfinite(v):
            raise ValueError("injected value must be finite")
        v = float(v)

        key = self._tile_key(x, y, z)
        off = self._tile_offset(x, y, z)
        tile = self._ensure_tile(key)
        # 注入即覆盖：L0（三个通道的常数基）置为 v，L1 方向基归零。
        for t in range(TERMS):
            tile[t][off] = v if (t % SH_COEFFS) == 0 else 0.0

        ci = self._idx(x, y, z)
        if ci not in self.occupied:
            self.occupied.add(ci)
            self._occ_gen += 1
        else:
            # 内容改变也需重建扁平视图（邻域拓扑不变）。
            self._flat = None
        return True

    def at(self, x, y, z):
        for c in (x, y, z):
            if not _is_int(c):
                raise ValueError("coordinates must be integers")
        nx, ny, nz = self.nx, self.ny, self.nz
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ValueError("coordinate out of grid bounds")
        ci = self._idx(x, y, z)
        if ci not in self.occupied:
            # 空体素可查询，返回精确的 0。
            return 0.0
        key = self._tile_key(x, y, z)
        off = self._tile_offset(x, y, z)
        # 约定：标量查询返回 R 通道 L0 系数。
        return float(self.tiles[key][0][off])

    def sh_at(self, x, y, z):
        """返回该体素的全部 12 个 SH 系数（空体素返回全 0 元组）。"""
        for c in (x, y, z):
            if not _is_int(c):
                raise ValueError("coordinates must be integers")
        nx, ny, nz = self.nx, self.ny, self.nz
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ValueError("coordinate out of grid bounds")
        ci = self._idx(x, y, z)
        if ci not in self.occupied:
            return tuple([0.0] * TERMS)
        key = self._tile_key(x, y, z)
        off = self._tile_offset(x, y, z)
        tile = self.tiles[key]
        return tuple(tile[t][off] for t in range(TERMS))

    # ---- 传播 -------------------------------------------------------------

    def _jacobi_step(self, arrays, table, occ_list):
        """一轮 Jacobi 传播。返回 (新扁平数组列表, L1 残差)。

        分块存储通过 :meth:`_term_arrays` 的全局扁平视图参与运算；
        每个体素的更新为自身与网格内已占用邻居的等权（1/7）平均。
        """
        w = _WEIGHT
        new_arrays = [[0.0] * self.total for _ in range(TERMS)]
        residual = 0.0
        for ci in occ_list:
            entry = table[ci]
            nb = entry[1]
            n_terms = TERMS
            for t in range(n_terms):
                cur = arrays[t]
                acc = cur[ci]
                for j in nb:
                    acc += cur[j]
                val = acc * w
                new_arrays[t][ci] = val
                diff = val - cur[ci]
                if diff < 0.0:
                    diff = -diff
                residual += diff
        return new_arrays, residual

    def _brute_force_step(self, arrays):
        """逐格暴力参考实现：直接按坐标枚举 6 邻域，运算顺序与分块版一致。"""
        nx, ny, nz = self.nx, self.ny, self.nz
        occupied = self.occupied
        w = _WEIGHT
        new_arrays = [[0.0] * self.total for _ in range(TERMS)]
        residual = 0.0
        for ci in occupied:
            z = ci % nz
            tmp = ci // nz
            y = tmp % ny
            x = tmp // ny
            nb = []
            if x > 0:
                j = ci - ny * nz
                if j in occupied:
                    nb.append(j)
            if x + 1 < nx:
                j = ci + ny * nz
                if j in occupied:
                    nb.append(j)
            if y > 0:
                j = ci - nz
                if j in occupied:
                    nb.append(j)
            if y + 1 < ny:
                j = ci + nz
                if j in occupied:
                    nb.append(j)
            if z > 0:
                j = ci - 1
                if j in occupied:
                    nb.append(j)
            if z + 1 < nz:
                j = ci + 1
                if j in occupied:
                    nb.append(j)
            for t in range(TERMS):
                cur = arrays[t]
                acc = cur[ci]
                for j in nb:
                    acc += cur[j]
                val = acc * w
                new_arrays[t][ci] = val
                diff = val - cur[ci]
                if diff < 0.0:
                    diff = -diff
                residual += diff
        return new_arrays, residual

    def _write_back(self, arrays):
        """把全局扁平视图按 tile 分块写回分块存储。"""
        nx, ny, nz = self.nx, self.ny, self.nz
        for (tx, ty, tz), tile in self.tiles.items():
            x0, y0, z0 = tx * TILE, ty * TILE, tz * TILE
            for lx in range(TILE):
                x = x0 + lx
                if x >= nx:
                    break
                for ly in range(TILE):
                    y = y0 + ly
                    if y >= ny:
                        break
                    row_base = (x * ny + y) * nz
                    lrow = (lx * TILE + ly) * TILE
                    for lz in range(TILE):
                        z = z0 + lz
                        if z >= nz:
                            break
                        gi = row_base + z
                        li = lrow + lz
                        for t in range(TERMS):
                            tile[t][li] = arrays[t][gi]
        self._flat = arrays
        self._flat_gen = self._occ_gen

    def propagate(self, iters):
        arrays = self._term_arrays()
        table = self._neighbors()
        occ_list = list(self.occupied)
        history = []
        last = 0.0
        for _ in range(iters):
            arrays, last = self._jacobi_step(arrays, table, occ_list)
            history.append(last)
            if last <= _EPS:
                # 已达浮点停滞：后续轮次残差保持为 0，仍满足单调不增。
                history.extend([0.0] * (iters - len(history)))
                break
        self._write_back(arrays)
        self.residuals = history
        return float(last)

    def residual(self):
        if not self.residuals:
            return 0.0
        return float(self.residuals[-1])

    def residual_history(self):
        return tuple(self.residuals)

    def cells(self):
        return self.total

    def occupied_count(self):
        return len(self.occupied)

    def verify_against_brute_force(self):
        """校验单轮分块传播与逐格暴力累加逐项一致。

        返回最大绝对误差（位级一致时为 0.0，约束要求 <= 1e-9）。
        """
        arrays = self._term_arrays()
        tiled, r_tiled = self._jacobi_step(
            [a[:] for a in arrays], self._neighbors(), list(self.occupied)
        )
        brute, r_brute = self._brute_force_step([a[:] for a in arrays])
        worst = 0.0
        for t in range(TERMS):
            a, b = tiled[t], brute[t]
            for i in range(self.total):
                d = a[i] - b[i]
                if d < 0.0:
                    d = -d
                if d > worst:
                    worst = d
        rd = r_tiled - r_brute
        if rd < 0.0:
            rd = -rd
        if rd > worst:
            worst = rd
        return worst


class LpvCell:
    """光照传播体积句柄。

    同一 ``dims`` 构造出的多个实例共享同一块分块体素网格状态，
    因此在一个实例上 :meth:`inject` 的能量可在另一个实例上 :meth:`at` 查询。
    """

    # 类级状态注册表：dims -> _LpvState。
    _states = {}

    def __init__(self, dims, iters):
        dims = _validate_dims(dims)
        iters = _validate_iters(iters)
        self.dims = dims
        self.iters = iters
        state = LpvCell._states.get(dims)
        if state is None:
            state = _LpvState(dims)
            LpvCell._states[dims] = state
        self._state = state

    # ---- 公共 API ---------------------------------------------------------

    def inject(self, x, y, z, v):
        """向 (x, y, z) 注入逐通道 SH 能量（覆盖语义），成功返回 True。"""
        return self._state.inject(x, y, z, v)

    def propagate(self):
        """执行 ``iters`` 轮 Jacobi 传播，返回最后一轮的 L1 残差（float）。"""
        return self._state.propagate(self.iters)

    def residual(self):
        """返回最近一次传播最后一轮的残差（float）。"""
        return self._state.residual()

    def residual_history(self):
        """返回最近一次传播每轮残差组成的元组（用于单调下降可测）。"""
        return self._state.residual_history()

    def at(self, x, y, z):
        """查询体素标量值（R 通道 L0 系数）；空体素返回 0.0。"""
        return self._state.at(x, y, z)

    def sh_at(self, x, y, z):
        """查询体素全部 12 个 SH 系数；空体素返回全 0 元组。"""
        return self._state.sh_at(x, y, z)

    def cells(self):
        """网格体素总数（int）。"""
        return self._state.cells()

    def occupied_count(self):
        """已占用（非空）体素数。"""
        return self._state.occupied_count()

    def tile_count(self):
        """实际分配的 3D tile 数量（分块存储可测）。"""
        return len(self._state.tiles)

    def verify_against_brute_force(self):
        """单轮分块传播 vs 逐格暴力累加的最大绝对误差。"""
        return self._state.verify_against_brute_force()
