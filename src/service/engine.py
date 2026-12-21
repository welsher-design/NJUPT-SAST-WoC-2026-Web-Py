"""检索引擎（baseline：PyTorch 逐张推理 + Faiss IndexFlatIP）

设计要点：
- torch/torchvision/faiss/PIL 全部延迟导入（在 load/search 内），模块本身
  可被轻量测试环境导入，路由层可用桩引擎单测；
- load()：读 checkpoint（权重 + sku 映射 + 配置快照）与 build_index.py 预构建
  的 faiss 索引，冷启动秒级；
- search()：单张图 前处理 -> 嵌入 -> 检索，返回各阶段耗时（性能报告直接用）。
"""
import io
import time

import numpy as np


class RetrievalEngine:
    def __init__(self):
        self.net = None
        self.index = None
        self.idx_to_sku = None  # np.ndarray[int64]，行号 -> SKU
        self.device = None
        self.img_size = 224
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self, ckpt_path: str, index_path: str, sku_map_path: str,
             device: str | None = None) -> dict:
        import faiss
        import torch
        from src.data.dataset import build_transforms
        from src.models.model import ProductNet

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg, sku_to_idx = ckpt["config"], ckpt["sku_to_idx"]
        self.img_size = cfg["data"]["img_size"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        net = ProductNet(cfg["model"]["backbone"], cfg["model"]["embed_dim"],
                         pretrained=False, num_classes=len(sku_to_idx))
        net.load_state_dict(ckpt["model"])
        net.to(self.device).eval()
        self.net, self._torch = net, torch
        self.tf = build_transforms(self.img_size, train=False)

        self.index = faiss.read_index(str(index_path))
        self.idx_to_sku = np.load(sku_map_path)
        self._ready = True
        return {"index_size": int(self.index.ntotal), "device": self.device,
                "img_size": self.img_size}

    def search(self, image_bytes: bytes, k: int = 10):
        """返回 (results, timings)。results=[{sku, score}]，timings 为各阶段毫秒。"""
        if not self._ready:
            raise RuntimeError("engine not loaded")
        from PIL import Image

        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        t1 = time.perf_counter()
        with self._torch.no_grad():
            emb = self.net(x).float().cpu().numpy()
        t2 = time.perf_counter()
        scores, ids = self.index.search(emb, k)
        t3 = time.perf_counter()

        results = [{"sku": int(self.idx_to_sku[int(i)]), "score": float(s)}
                   for i, s in zip(ids[0], scores[0]) if i >= 0]
        timings = {"preprocess_ms": round((t1 - t0) * 1000, 2),
                   "embed_ms": round((t2 - t1) * 1000, 2),
                   "search_ms": round((t3 - t2) * 1000, 2),
                   "total_ms": round((t3 - t0) * 1000, 2)}
        return results, timings
