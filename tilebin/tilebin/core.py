"""tilebin 核心 API（初始未实现，仅标准库）。"""


class TileBin:
    def __init__(self, tiles_x, tiles_y, w, h):
        """构造"""
        raise NotImplementedError

    def assign(self, lights):
        """分配"""
        raise NotImplementedError

    def bucket(self, i, j):
        """取块光源"""
        raise NotImplementedError
