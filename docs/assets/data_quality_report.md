# 数据集质量报告（由 scripts/explore_data.py 自动生成）

- train 图片数：141,931，SKU 数：9,691
- test 图片数：55,376，SKU 数：9,691
- 单 SKU 图片数：max 81 / median 12 / min 2（不均衡比 40.5x）
- 前 1000 个 SKU 覆盖 25.2% 训练图片（长尾）
- 完整性抽查：train 缺失 0/2000，test 缺失 0/2000

![类别分布](class_distribution.png)