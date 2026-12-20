"""数据集探索脚本（Products-10K）

统计 train/test 的 SKU 数与图片数，检查标注完整性，并绘制类别分布长尾图。
产出：
  - 终端统计报告
  - docs/assets/class_distribution.png（train 类别分布，设计文档用）
  - docs/assets/data_quality_report.md（数字快照，供文档引用）

用法（项目根目录下）：
  python scripts/explore_data.py --data-root data
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无显示器环境直接出图
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd


def _setup_font() -> dict:
    """跨平台字体回退：优先中文（Windows/macOS/常见 Linux 中文字体），
    都没有则降级为英文标签，保证脚本在任何机器上都不出乱码图。"""
    cjk_candidates = ["Microsoft YaHei", "SimHei", "PingFang SC",
                      "Noto Sans CJK SC", "WenQuanYi Micro Hei"]
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in cjk_candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return {"title_longtail": "类别分布长尾曲线（train）",
                    "xlabel": "SKU（按图片数降序）", "ylabel": "图片数",
                    "title_share": "头部/腰部/尾部图片占比", "ylabel_share": "图片数占比",
                    "labels": ["头部 SKU(前1000)", "腰部 SKU(1000-5000)", "尾部 SKU(5000+)"]}
    plt.rcParams["axes.unicode_minus"] = False
    return {"title_longtail": "Long-tail class distribution (train)",
            "xlabel": "SKU (sorted by #images desc)", "ylabel": "#images",
            "title_share": "Image share: head / mid / tail", "ylabel_share": "image share",
            "labels": ["Head (top-1000 SKU)", "Mid (1000-5000)", "Tail (5000+)"]}


L = _setup_font()  # 图表文案（随字体环境自动中/英）


def load_manifest(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # 我们只信 img_file 列，local_path 是数据提供者的本机路径，直接丢弃
    return df[["img_file", "sku", "width", "height", "nbytes"]]


def check_images(df: pd.DataFrame, images_root: Path, split: str) -> dict:
    """检查 csv 里每个 img_file 都能在磁盘上找到（抽样 2000 张，全量遍历太慢）。"""
    sample = df.sample(n=min(2000, len(df)), random_state=42)
    missing = [p for p in sample["img_file"] if not (images_root / p).exists()]
    return {"split": split, "sampled": len(sample), "missing": len(missing)}


def plot_longtail(vc: pd.Series, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # 左图：按 SKU 排序的图片数曲线（长尾形态）
    axes[0].plot(range(len(vc)), vc.values, lw=1.2, color="#2563eb")
    axes[0].set_xlabel(L["xlabel"])
    axes[0].set_ylabel(L["ylabel"])
    axes[0].set_title(L["title_longtail"])
    axes[0].grid(alpha=0.3)

    # 右图：头部 / 腰部 / 尾部 的占比
    total = vc.sum()
    head = vc.head(1000).sum() / total      # 前 1000 个 SKU
    mid = vc.iloc[1000:5000].sum() / total  # 中间 4000 个
    tail = vc.iloc[5000:].sum() / total     # 最后 ~4700 个
    bars = axes[1].bar(L["labels"], [head, mid, tail],
                       color=["#ef4444", "#f59e0b", "#10b981"])
    for b, v in zip(bars, [head, mid, tail]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center")
    axes[1].set_ylabel(L["ylabel_share"])
    axes[1].set_title(L["title_share"])
    axes[1].set_ylim(0, max(head, mid, tail) + 0.12)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    root = Path(args.data_root)
    assets = Path("docs/assets")
    assets.mkdir(parents=True, exist_ok=True)

    train = load_manifest(root / "manifest_train.csv")
    test = load_manifest(root / "manifest_test.csv")

    quality = [check_images(train, root / "images", "train"),
               check_images(test, root / "images", "test")]

    vc = train["sku"].value_counts().sort_values(ascending=False)
    stats = {
        "train_images": len(train),
        "test_images": len(test),
        "train_skus": train["sku"].nunique(),
        "test_skus": test["sku"].nunique(),
        "max_per_sku": int(vc.max()),
        "median_per_sku": float(vc.median()),
        "min_per_sku": int(vc.min()),
        "imbalance_ratio": float(vc.max() / vc.min()),
        "head1000_share": float(vc.head(1000).sum() / len(train)),
    }

    print("=" * 46)
    print("Products-10K 数据集探索报告")
    print("=" * 46)
    print(f"train 图片: {stats['train_images']:,}  |  SKU 数: {stats['train_skus']:,}")
    print(f"test  图片: {stats['test_images']:,}  |  SKU 数: {stats['test_skus']:,}")
    print(f"单个 SKU 图片数: 最多 {stats['max_per_sku']:,} / 中位 {stats['median_per_sku']:.0f} / 最少 {stats['min_per_sku']:,}")
    print(f"不均衡比 (max/min): {stats['imbalance_ratio']:.1f}x")
    print(f"前 1000 个 SKU 覆盖了 {stats['head1000_share']:.1%} 的训练图片")
    print("-" * 46)
    print("图片完整性抽查（各抽 2000 张）:")
    for q in quality:
        status = "OK" if q["missing"] == 0 else f"缺失 {q['missing']} 张!"
        print(f"  [{q['split']}] 抽查 {q['sampled']} 张 -> {status}")

    plot_longtail(vc, assets / "class_distribution.png")

    lines = [
        "# 数据集质量报告（由 scripts/explore_data.py 自动生成）",
        "",
        f"- train 图片数：{stats['train_images']:,}，SKU 数：{stats['train_skus']:,}",
        f"- test 图片数：{stats['test_images']:,}，SKU 数：{stats['test_skus']:,}",
        f"- 单 SKU 图片数：max {stats['max_per_sku']:,} / median {stats['median_per_sku']:.0f} / min {stats['min_per_sku']:,}（不均衡比 {stats['imbalance_ratio']:.1f}x）",
        f"- 前 1000 个 SKU 覆盖 {stats['head1000_share']:.1%} 训练图片（长尾）",
        f"- 完整性抽查：train 缺失 {quality[0]['missing']}/{quality[0]['sampled']}，test 缺失 {quality[1]['missing']}/{quality[1]['sampled']}",
        "",
        "![类别分布](class_distribution.png)",
    ]
    (assets / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"图表与报告已写入 {assets}/")


if __name__ == "__main__":
    main()
