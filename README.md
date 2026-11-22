# multimodal-llm-eval

> 多模态大模型推理与评测实践

用 PyTorch 搭建多模态大模型的解码与推理流程，在同一条链路上对比不同解码与量化配置对输出质量、显存和时延的影响，产出可复现的评测脚本与实验报告。

## 背景

多模态大模型的实际部署同时受三件事约束：**输出质量、显存占用、推理时延**。解码策略影响生成质量与时延，量化压缩显存与算力开销、但会带来质量损失 —— 三者之间存在权衡，需要在同一条推理链路上以可比、可复现的方式测量。

## 评测设计

| 变量 | 观测指标 |
| --- | --- |
| 解码配置 | 输出质量、时延 |
| 量化配置 | 输出质量、显存、时延 |

## 实现路径

- 基于 PyTorch 搭建多模态大模型解码与推理流程
- 在 GPU 服务器上完成部署与批量推理
- 用 profiling 定位耗时环节
- 沉淀可复现的评测脚本与实验报告

## 产出

- 可复现的评测脚本
- 实验报告

## 代码

```
src/mm_eval/
  config.py    # DecodingConfig / QuantConfig / BenchmarkConfig
  decoding.py  # greedy / temperature / top-k / top-p 采样
  backends.py  # Backend 协议、SyntheticBackend（离线）、对称量化模拟
  metrics.py   # 时延分位、token 级一致率
  runner.py    # decoding × quantization 网格评测
  report.py    # Markdown / JSON 报告
tests/         # 21 个单元测试
```

## 运行

```bash
python -m unittest discover -s tests -t .   # 21 个测试
PYTHONPATH=src python -m mm_eval            # 打印 4×4 配置对比表
PYTHONPATH=src python -m mm_eval --json
```

默认使用 `SyntheticBackend`：确定性 logits + 解析时延模型，无 GPU 也能跑通整条评测链路；接入真实权重时实现 `Backend` 协议的 `logits()` 与 `latency_ms()` 两个方法即可。

## 关键词

`多模态大模型` · `PyTorch` · `解码策略` · `量化` · `显存 / 时延评测` · `GPU profiling`

## 联系

[1185099837@qq.com](mailto:1185099837@qq.com) · [@Yiheng-Hu-Henry](https://github.com/Yiheng-Hu-Henry)
