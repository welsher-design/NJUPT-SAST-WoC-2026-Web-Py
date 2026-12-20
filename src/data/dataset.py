"""Products-10K 数据集组件：分层 train/val 切分 + 类平衡采样 + 数据增广

设计要点（对应 docs/design.md 痛点 1：类别长尾）：
1. train/val 按 SKU 分层切分——每个 SKU 两侧都有图，val 专用于调参；
   官方 test 只做最终评测，绝不参与调参（防数据泄漏）。
2. WeightedRandomSampler 类平衡采样——按"类别"而非"图片数"出图，
   让 81 张的头部类和 2 张的尾部类在训练中出现机会均等。
3. 训练增广模拟"买家秀"拍摄差异（裁剪/翻转/色彩扰动）；
   验证与推理用确定性预处理（Resize + CenterCrop）。

Windows 注意：多进程 DataLoader（num_workers > 0）必须放在
if __name__ == "__main__": 保护块内运行，否则会无限递归创建子进程。

冒烟测试（项目根目录运行）：
    python -m src.data.dataset --data-root data
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- 变换
def build_transforms(img_size: int = 224, train: bool = True) -> transforms.Compose:
    """训练用随机增广，验证/推理用确定性预处理（ImageNet 归一化口径）。"""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),  # 短边缩放，保持纵横比
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------- 切分
def split_train_val(manifest_csv: Path, val_ratio: float = 0.1,
                    seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按 SKU 分层切分。

    每个 SKU（>=2 张图）抽约 val_ratio 到 val，其余留 train，
    保证 9,691 个 SKU 全部在 val 中有评测样本；min 类 2 张时
    train 侧只剩 1 张，靠增广与类平衡采样缓解，属可接受代价。
    """
    df = pd.read_csv(manifest_csv)
    rng = np.random.default_rng(seed)
    val_idx = []
    for _, sub in df.groupby("sku"):
        n = len(sub)
        if n < 2:
            continue  # 只剩 1 张的类全留 train（本数据集 min=2，不会触发）
        n_val = max(1, round(n * val_ratio))
        chosen = rng.choice(sub.index.to_numpy(), size=n_val, replace=False)
        val_idx.extend(chosen.tolist())
    val_mask = df.index.isin(val_idx)
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


# ---------------------------------------------------------------- Dataset
class ProductDataset(Dataset):
    """返回 (image_tensor, class_index)。sku -> 连续类别索引（ArcFace 需要）。"""

    def __init__(self, df: pd.DataFrame, images_root: Path,
                 transform: transforms.Compose):
        self.images_root = Path(images_root)
        self.transform = transform
        self.img_files = df["img_file"].tolist()
        # 类别表固定按 sku 值排序，保证任何一次构建映射一致（可复现）
        self.skus = sorted(df["sku"].unique().tolist())
        self.sku_to_idx = {s: i for i, s in enumerate(self.skus)}
        self.labels = [self.sku_to_idx[s] for s in df["sku"]]

    def __len__(self) -> int:
        return len(self.img_files)

    def __getitem__(self, idx: int):
        path = self.images_root / self.img_files[idx]
        img = Image.open(path).convert("RGB")  # 统一 3 通道，兼容灰度/带透明通道图
        return self.transform(img), self.labels[idx]

    @property
    def num_classes(self) -> int:
        return len(self.skus)


# ---------------------------------------------------------------- 采样
def make_class_balanced_sampler(dataset: ProductDataset) -> WeightedRandomSampler:
    """每张样本的抽中权重 = 1 / 其类别图片数 → 每个 SKU 等概率出图。"""
    counts = Counter(dataset.labels)
    weights = torch.DoubleTensor([1.0 / counts[l] for l in dataset.labels])
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


# ---------------------------------------------------------------- 冒烟测试
def _smoke_test(data_root: Path):
    print("=" * 50)
    print("dataset.py 冒烟测试")
    print("=" * 50)
    train_df, val_df = split_train_val(data_root / "manifest_train.csv")
    print(f"分层切分: train {len(train_df):,} / val {len(val_df):,}")
    both = set(train_df['sku']) & set(val_df['sku'])
    total_skus = len(set(train_df['sku']) | set(val_df['sku']))
    print(f"SKU 总数 {total_skus}，两侧都有图: {len(both)}，"
          f"单图类全留 train: {total_skus - len(both)}（真实数据 min=2，此值应为 0）")

    train_set = ProductDataset(train_df, data_root / "images", build_transforms(train=True))
    val_set = ProductDataset(val_df, data_root / "images", build_transforms(train=False))
    print(f"类别数: {train_set.num_classes}（train/val 应一致: {val_set.num_classes}）")

    loader = DataLoader(train_set, batch_size=256, sampler=make_class_balanced_sampler(train_set),
                        num_workers=0, drop_last=True)
    imgs, labels = next(iter(loader))
    print(f"一个 batch: images {tuple(imgs.shape)}, dtype {imgs.dtype}, "
          f"像素范围 [{imgs.min():.2f}, {imgs.max():.2f}]")
    print(f"batch 内类别数: {len(set(labels.tolist()))}/256（类平衡下应远高于随机采样的少数几类）")

    # 验证"等概率"：跨 epoch 采 20 个 batch（5120 张），头/尾类被抽次数应接近
    # 注意：for 循环遍历 DataLoader 在采样器耗尽一个 epoch 后会直接结束，
    # 跨 epoch 累计必须用外层 while 重建迭代器。
    target = 20 * loader.batch_size
    seen, total = Counter(), 0
    while total < target:
        for _, lb in loader:
            seen.update(lb.tolist())
            total += len(lb)
            if total >= target:
                break
    freqs = np.array([seen.get(c, 0) for c in range(train_set.num_classes)])
    exp = target / train_set.num_classes
    print(f"采样 {total} 张: 出现类别 {len(seen)}/{train_set.num_classes}, "
          f"每类被抽次数 min {freqs.min()} / max {freqs.max()}（期望约 {exp:.0f}，"
          f"正常统计波动范围内即视为均匀）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    _smoke_test(Path(args.data_root))
