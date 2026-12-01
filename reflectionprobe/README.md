# reflectionprobe

## 题面（可直接粘贴）

反射探针（立方体贴图 + 视差校正 + 混合半径）。约束：采样方向由反射向量与探针朝向解析给出（≤1e-9）；视差校正按包围盒求交得到命中点，与解析求交 ≤1e-9；两探针在混合半径内按距离权重混合且权重和为 1（≤1e-12）；混合半径外必须硬切换（不得残留权重，≤1e-12）；退化包围盒（零体积）不参与视差但仍可采样；1 万次查询不超过 500 ms；非法探针位置与非法混合半径可区分报错。 工作目录为仓库内的 reflectionprobe/。 验收：cd reflectionprobe && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd reflectionprobe && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
