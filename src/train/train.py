"""Products-10K 训练脚本：ResNet-18 + ArcFace，类平衡采样，val 上评 Recall@K

用法：
    python -m src.train.train --config configs/base.yaml          # 正式训练
    python -m src.train.train --config configs/base.yaml --limit-train 500 --limit-val 200 --epochs 1
        # 冒烟训练：先确认整条 pipeline 能跑通再开正式训练

产出（models/ 与 runs/ 均在 .gitignore 中，不入库）：
    models/best.pt   —— val Recall@1 最优的 checkpoint（含 sku_to_idx 映射与配置快照）
    models/last.pt   —— 每个 epoch 结束后覆盖写入
    runs/train_log.txt —— 逐 epoch 日志

复现性约定：固定 seed；checkpoint 内保存 sku_to_idx 与完整配置快照，
推理侧必须用 checkpoint 里的映射，不得重新构建。
训练中断后可用 --resume 从 models/last.pt 续训（含优化器与调度器状态）。
"""
import argparse
import math
import random
import time
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import (ProductDataset, build_transforms,
                              make_class_balanced_sampler, split_train_val)
from src.models.model import ProductNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- 嵌入与评测
@torch.no_grad()
def embed_dataset(net: ProductNet, dataset, device: str,
                  batch_size: int, num_workers: int):
    """整库前向，返回 (embeddings [N,512] float32 numpy, labels [N] numpy)。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device == "cuda")
    embs, labels = [], []
    net.eval()
    for imgs, lb in loader:
        imgs = imgs.to(device, non_blocking=True)
        embs.append(net(imgs).float().cpu().numpy())
        labels.append(lb.numpy())
    return np.concatenate(embs), np.concatenate(labels)


def recall_at_k(net, gallery_set, val_set, device: str, batch_size: int,
                num_workers: int, ks=(1, 5, 10)) -> dict:
    """检索评测协议：gallery=train 全库 embedding（必须用确定性预处理构建，
    不可带训练增广），query=val；L2 归一化后内积即余弦相似度，
    top-K 内命中同 SKU 记为召回。"""
    g_emb, g_lb = embed_dataset(net, gallery_set, device, batch_size, num_workers)
    q_emb, q_lb = embed_dataset(net, val_set, device, batch_size, num_workers)

    index = faiss.IndexFlatIP(g_emb.shape[1])
    index.add(g_emb)
    _, top_ids = index.search(q_emb, max(ks))          # [Q, max(ks)]
    hits = g_lb[top_ids] == q_lb[:, None]              # [Q, max(ks)]
    return {f"R@{k}": float(hits[:, :k].any(axis=1).mean()) for k in ks}


# ---------------------------------------------------------------- 训练
def train_one_epoch(net, loader, optimizer, device: str, use_amp: bool):
    net.train()
    total_loss, correct, seen = 0.0, 0, 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = net(imgs, labels)
            loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖配置里的 epochs")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--limit-train", type=int, default=None, help="冒烟：限制训练样本数")
    ap.add_argument("--limit-val", type=int, default=None, help="冒烟：限制验证样本数")
    ap.add_argument("--resume", action="store_true", help="从 models/last.pt 断点续训")
    ap.add_argument("--no-amp", action="store_true", help="禁用 bf16 混合精度（诊断用）")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="每 N 个 epoch 做一次 val 检索评测（数据管线慢的机器建议 3）")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    seed = cfg.get("seed", 42)
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    if device == "cuda":
        torch.backends.cudnn.benchmark = True   # 固定输入尺寸下自动选最快卷积实现

    img_size = args.img_size or cfg["data"]["img_size"]
    batch_size = args.batch_size or cfg["data"]["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else cfg["data"]["num_workers"]
    epochs = args.epochs or cfg["train"]["epochs"]

    # ---- 数据
    data_root = Path(cfg["data"]["root"])
    train_df, val_df = split_train_val(data_root / "manifest_train.csv",
                                       cfg["eval"]["val_ratio"], seed)
    if args.limit_train:
        train_df = train_df.sample(min(args.limit_train, len(train_df)), random_state=seed)
    if args.limit_val:
        # 冒烟模式：val 查询必须落在 gallery 的类别空间内（正式训练天然满足）
        val_df = val_df[val_df["sku"].isin(set(train_df["sku"]))]
        val_df = val_df.sample(min(args.limit_val, len(val_df)), random_state=seed)



    train_set = ProductDataset(train_df, data_root / "images", build_transforms(img_size, True))
    val_set = ProductDataset(val_df, data_root / "images", build_transforms(img_size, False))
    # val 的标签必须对齐 gallery（train_set）的类别映射，限制样本数时无以映射会错位
    val_set.labels = [train_set.sku_to_idx[s] for s in val_df["sku"]]
    # gallery 评测视角：与 train_set 同一批图片，但用确定性预处理（无随机增广）
    gallery_eval_set = ProductDataset(train_df, data_root / "images",
                                      build_transforms(img_size, False))
    gallery_eval_set.labels = list(train_set.labels)

    sampler = make_class_balanced_sampler(train_set)
    loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler,
                        num_workers=num_workers, pin_memory=device == "cuda",
                        drop_last=True, persistent_workers=num_workers > 0)

    # ---- 模型与优化器（超参全部来自配置文件，可追溯）
    net = ProductNet(cfg["model"]["backbone"], cfg["model"]["embed_dim"],
                     cfg["model"]["pretrained"], train_set.num_classes).to(device)
    tcfg = cfg["train"]
    optimizer = torch.optim.SGD(net.parameters(), lr=tcfg["lr"],
                                momentum=tcfg["momentum"], weight_decay=tcfg["weight_decay"])
    warmup = tcfg.get("warmup_epochs", 0)

    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        p = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- 日志与 checkpoint
    runs_dir, models_dir = Path("runs"), Path("models")
    runs_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    log_f = open(runs_dir / "train_log.txt", "a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"[cfg] device={device} amp={use_amp} epochs={epochs} bs={batch_size} "
        f"img={img_size} workers={num_workers} train={len(train_set)} val={len(val_set)} "
        f"classes={train_set.num_classes}")

    best_r1 = -1.0
    start_epoch = 1
    if args.resume and (models_dir / "last.pt").exists():
        ckpt = torch.load(models_dir / "last.pt", map_location=device, weights_only=False)
        try:
            net.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["sched"])
        except RuntimeError as e:
            raise SystemExit(
                "[resume] checkpoint 与当前配置不匹配（可能是旧的小样本冒烟存档）。\n"
                "请删除 models/last.pt 后不带 --resume 重新运行。\n原始错误: " + str(e))
        best_r1 = ckpt.get("best_r1", -1.0)
        start_epoch = ckpt["epoch"] + 1
        log(f"[resume] 从 epoch {start_epoch}/{epochs} 续训 (best R@1={best_r1:.4f})")
    elif args.resume:
        log("[resume] 未找到 models/last.pt，从头开始训练")

    for e in range(start_epoch, epochs + 1):
        t0 = time.time()
        loss, acc = train_one_epoch(net, loader, optimizer, device, use_amp)
        sched.step()
        train_time = time.time() - t0
        # 评测每 N 个 epoch 做一次（最后一个 epoch 强制评测），其余只训练
        metrics = None
        eval_time = 0.0
        if e % args.eval_every == 0 or e == epochs:
            t1 = time.time()
            metrics = recall_at_k(net, gallery_eval_set, val_set, device, batch_size, num_workers)
            eval_time = time.time() - t1
            msg = (f"[epoch {e}/{epochs}] loss={loss:.4f} acc={acc:.4f} lr={sched.get_last_lr()[0]:.4f} "
                   + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                   + f" time={train_time:.0f}s+eval{eval_time:.0f}s")
        else:
            msg = (f"[epoch {e}/{epochs}] loss={loss:.4f} acc={acc:.4f} lr={sched.get_last_lr()[0]:.4f} "
                   + f" time={train_time:.0f}s (未评测, 每{args.eval_every}个epoch评测一次)")
        log(msg)
        # 原子写入：先写临时文件再替换，防止崩溃时写一半的 last.pt 损坏
        tmp = models_dir / "last.pt.tmp"
        torch.save({"model": net.state_dict(), "sku_to_idx": train_set.sku_to_idx,
                    "config": cfg, "epoch": e, "val": metrics,
                    "optimizer": optimizer.state_dict(), "sched": sched.state_dict(),
                    "best_r1": best_r1}, tmp)
        tmp.replace(models_dir / "last.pt")
        if metrics and metrics["R@1"] > best_r1:
            best_r1 = metrics["R@1"]
            torch.save({"model": net.state_dict(), "sku_to_idx": train_set.sku_to_idx,
                        "config": cfg, "epoch": e, "val": metrics}, models_dir / "best.pt")
            log(f"[ckpt] new best R@1={best_r1:.4f} -> models/best.pt")
    log_f.close()
    print(f"done. best val R@1 = {best_r1:.4f}")


if __name__ == "__main__":
    main()
