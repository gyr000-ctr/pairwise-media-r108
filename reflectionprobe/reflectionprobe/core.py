"""reflectionprobe 核心 API（初始未实现，仅标准库）。"""


class ReflectionProbe:
    def __init__(self, pos, box, blend):
        """构造"""
        raise NotImplementedError

    def reflect(self, n, v):
        """反射方向"""
        raise NotImplementedError

    def blend_weights(self, p):
        """混合权重"""
        raise NotImplementedError
