# 基线服务镜像：CPU 推理（可复现优先；本地压测可用宿主机 GPU 环境跑 uvicorn）
FROM python:3.11-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    CKPT_PATH=/app/models/best.pt \
    INDEX_PATH=/app/models/gallery_full.faiss \
    SKU_MAP_PATH=/app/models/gallery_full_skus.npy

COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY src ./src
COPY configs ./configs

EXPOSE 8000
CMD ["uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
