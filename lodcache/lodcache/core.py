"""lodcache 核心 API（初始未实现，仅标准库）。"""


class LodCache:
    def __init__(self, cap):
        """构造"""
        raise NotImplementedError

    def insert(self, mesh, prio):
        """插入"""
        raise NotImplementedError

    def evict(self, n):
        """淘汰"""
        raise NotImplementedError

    def hits(self):
        """命中数"""
        raise NotImplementedError
