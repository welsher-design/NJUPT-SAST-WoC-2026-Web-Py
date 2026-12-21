"""离线预构建检索索引：全量 train 图 -> 嵌入 -> faiss IndexFlatIP 落盘

产物（写入 models/，均被 gitignore）：
  models/gallery_full.faiss       IndexFlatIP 索引
  models/gallery_full_skus.npy    行号 -> SKU 映射（与索引行序一一对应）

部署口径说明：服务 gallery 用全量 train（141,931 张，含验证切分的图片——部署时
它们都是合法底库），因此服务端 recall 口径优于 docs 评测协议（125,954 张），
两套数字在性能报告里分别注明，不可混用。

用法：python scripts/build_index.py --ckpt models/best.pt   （GPU 约 3-5 分钟，一次即可）
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ProductDataset, build_transforms
from src.models.model import ProductNet


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/best.pt")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-prefix", default="models/gallery_full")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sku_to_idx, cfg = ckpt["sku_to_idx"], ckpt["config"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    net = ProductNet(cfg["model"]["backbone"], cfg["model"]["embed_dim"],
                     pretrained=False, num_classes=len(sku_to_idx))
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    root = Path(args.data_root)
    df = pd.read_csv(root / "manifest_train.csv")  # 部署口径：全量 train
    ds = ProductDataset(df, root / "images", build_transforms(cfg["data"]["img_size"], train=False))
    ds.labels = [sku_to_idx[s] for s in df["sku"]]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device == "cuda")

    print(f"嵌入 {len(ds):,} 张图（device={device}）...", flush=True)
    embs = [net(imgs.to(device)).float().cpu().numpy() for imgs, _ in loader]
    embs = np.concatenate(embs)

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    faiss.write_index(index, f"{args.out_prefix}.faiss")
    np.save(f"{args.out_prefix}_skus.npy", df["sku"].to_numpy(dtype=np.int64))
    print(f"完成: {args.out_prefix}.faiss（{index.ntotal:,} 条） + {args.out_prefix}_skus.npy")


if __name__ == "__main__":
    main()
