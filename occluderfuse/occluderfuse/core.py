"""occluderfuse 核心 API（初始未实现，仅标准库）。"""


class OccluderFuse:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def add(self, poly):
        """加遮挡体"""
        raise NotImplementedError

    def outline(self):
        """融合轮廓"""
        raise NotImplementedError

    def segments(self):
        """段数"""
        raise NotImplementedError
