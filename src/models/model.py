"""模型组件：backbone + embedding + ArcFace 分类头

设计要点（对应 docs/design.md）：
1. ResNet-18（ImageNet 预训练）做 backbone，去掉分类 fc，接 Linear 投影到
   embed_dim 维，推理时输出 L2 归一化 embedding——余弦相似度即内积，
   之后可直接写入 Faiss IndexFlatIP。
2. ArcFace 加性角度间隔损失（Deng et al., CVPR 2019）：把分类问题搬到角度空间，
   给目标类加 m 的角度间隔，迫使同类样本聚拢、异类远离——细粒度检索主力损失；
   s=30, m=0.5 为论文标准配置（与 configs/base.yaml 保持一致）。
3. 训练走 arcface logits + CrossEntropyLoss；推理只用 backbone + embedding，
   ArcFace 分类头不参与部署。

冒烟测试（项目根目录运行）：
    python -m src.models.model
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ---------------------------------------------------------------- ArcFace
class ArcFace(nn.Module):
    """加性角度间隔分类头：输入 embedding，输出带间隔的缩放 logits。"""

    def __init__(self, in_features: int, num_classes: int,
                 s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m
        # 预计算常数，避免 forward 里反复算三角函数
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)            # cos(θ+m) 的合法上界
        self.mm = math.sin(math.pi - m) * m        # 越界时的单调线性回退

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(emb, dim=1), F.normalize(self.weight, dim=1))
        sine = torch.sqrt(torch.clamp(1.0 - cosine * cosine, 0.0, 1.0))
        phi = cosine * self.cos_m - sine * self.sin_m            # cos(θ + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.s


# ---------------------------------------------------------------- 主模型
class ProductNet(nn.Module):

    def __init__(self, backbone: str = "resnet18", embed_dim: int = 512,
                 pretrained: bool = True, num_classes: Optional[int] = None):
        super().__init__()
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone == "mobilenetv3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            feat_dim = net.classifier[3].in_features
            net.classifier = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"unsupported backbone: {backbone}")
        self.embed = nn.Linear(feat_dim, embed_dim)
        self.arcface = ArcFace(embed_dim, num_classes) if num_classes else None

    def forward(self, x: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.backbone(x)
        if feat.dim() > 2:
            feat = torch.flatten(feat, 1)
        emb = self.embed(feat)
        if labels is not None and self.arcface is not None:
            return self.arcface(emb, labels)   # 训练路径：带间隔 logits
        return F.normalize(emb, dim=1)         # 推理路径：归一化 embedding


# ---------------------------------------------------------------- 冒烟测试
def _smoke_test():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 50)
    print("model.py 冒烟测试")
    print("=" * 50)
    print(f"设备: {dev}")
    net = ProductNet(pretrained=True, num_classes=100).to(dev)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"参数量: {n_params:.1f}M")

    x = torch.randn(8, 3, 224, 224, device=dev)
    labels = torch.randint(0, 100, (8,), device=dev)

    net.train()
    logits = net(x, labels)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    grads_ok = net.embed.weight.grad is not None and net.backbone.conv1.weight.grad is not None
    print(f"训练路径: logits {tuple(logits.shape)}, loss {loss.item():.3f}, 反向传播梯度存在: {grads_ok}")

    net.eval()
    with torch.no_grad():
        emb = net(x)
    print(f"推理路径: embedding {tuple(emb.shape)}, "
          f"L2 范数 {emb.norm(dim=1).mean().item():.4f}（应≈1）")


if __name__ == "__main__":
    _smoke_test()
