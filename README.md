# NJUPT-SAST WoC 2026 - 图像商品检索

基于 Products-10K 数据集的商品图像检索系统：训练 embedding 模型实现 Top-K 商品检索，
以微服务形式部署（FastAPI + docker-compose），包含推理性能优化与完整评测报告。

## 目录结构

```
├── configs/        # 训练/评估超参数（可复现的关键，每组实验留快照）
├── data/           # 数据集（gitignore，不入库）
├── models/         # 模型权重与向量索引（gitignore，不入库）
├── src/
│   ├── data/       # Dataset、预处理、train/test 划分
│   ├── models/     # backbone、损失函数
│   ├── train/      # 训练与评估脚本
│   ├── service/    # FastAPI 服务
│   └── benchmark/  # 压测与 profile 脚本
├── scripts/        # 数据下载、索引构建等工具脚本
└── docs/           # 设计文档与性能报告
```

## 快速开始

（待补充：环境安装、数据准备、训练、启动服务）

## 文档

- [docs/design.md](docs/design.md) —— 模型设计与算法优化说明
- [docs/benchmark.md](docs/benchmark.md) —— 推理性能分析与优化报告
