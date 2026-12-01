# occluderfuse

## 题面（可直接粘贴）

遮挡体融合（并集轮廓 + 双向链表维护）。约束：融合后轮廓为输入遮挡体的并集边界，与逐像素覆盖并集一致（≤1e-9）；必须用双向链表维护轮廓序，插入/删除后链表首尾闭合（可测）；轮廓段数不超过输入边数之和；1 万遮挡体不超过 600 ms；非法遮挡体（自交）与非法顶点数可区分报错。 工作目录为仓库内的 occluderfuse/。 验收：cd occluderfuse && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd occluderfuse && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
