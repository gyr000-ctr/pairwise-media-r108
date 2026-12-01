"""lpvcell 核心 API（初始未实现，仅标准库）。"""


class LpvCell:
    def __init__(self, dims, iters):
        """构造"""
        raise NotImplementedError

    def inject(self, x, y, z, v):
        """注入"""
        raise NotImplementedError

    def propagate(self):
        """传播"""
        raise NotImplementedError

    def at(self, x, y, z):
        """取值"""
        raise NotImplementedError
