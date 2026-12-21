"""FastAPI 服务（API 规范尚未发布，先按合理假设实现，规范发布后只改路由层）

接口：
- GET  /health      ：存活/就绪探测（docker healthcheck 用）
- POST /v1/search   ：multipart 上传图片，返回 Top-K {sku, score} + 各阶段耗时

配置（环境变量）：CKPT_PATH / INDEX_PATH / SKU_MAP_PATH
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from .engine import RetrievalEngine

engine = RetrievalEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    info = engine.load(os.environ.get("CKPT_PATH", "models/best.pt"),
                       os.environ.get("INDEX_PATH", "models/gallery_full.faiss"),
                       os.environ.get("SKU_MAP_PATH", "models/gallery_full_skus.npy"))
    print(f"[service] engine loaded: {info}", flush=True)
    yield


app = FastAPI(title="Product Image Retrieval", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ready": engine.ready,
            "index_size": int(engine.index.ntotal) if engine.index is not None else None,
            "device": engine.device}


@app.post("/v1/search")
async def search(image: UploadFile = File(...),
                 k: int = Query(default=10, ge=1, le=100, description="返回 Top-K")):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="model loading, try later")
    data = await image.read()
    try:
        results, timings = engine.search(data, k)
    except Exception as e:  # 图片解码失败等
        raise HTTPException(status_code=400, detail=f"invalid image: {e}") from e
    return {"results": results, "timings": timings}
