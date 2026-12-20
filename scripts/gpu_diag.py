"""GPU 分级诊断：从轻到重逐项测试，定位训练崩溃发生在哪一层

用法：python scripts/gpu_diag.py
把完整输出发回给协作者。任何一步 FAIL，其后步骤不用看。
"""
import sys

import torch
from torchvision import models

CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


@check("1. 大块显存分配 (256x3x224x224 fp32)")
def _(dev):
    x = torch.randn(256, 3, 224, 224, device=dev)
    s = x.sum().item()
    del x
    return f"sum={s:.3e}"


@check("2. ResNet-18 forward, bs=256, fp32")
def _(dev):
    net = models.resnet18().to(dev)
    x = torch.randn(256, 3, 224, 224, device=dev)
    with torch.no_grad():
        y = net(x)
    assert y.shape == (256, 1000)
    del net, x, y
    torch.cuda.empty_cache()
    return "forward ok"


@check("3. ResNet-18 forward+backward, bs=256, fp32")
def _(dev):
    net = models.resnet18().to(dev)
    x = torch.randn(256, 3, 224, 224, device=dev)
    y = net(x)
    y.sum().backward()
    del net, x, y
    torch.cuda.empty_cache()
    return "backward ok"


@check("4. bf16 autocast forward+backward, bs=256")
def _(dev):
    net = models.resnet18().to(dev)
    x = torch.randn(256, 3, 224, 224, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = net(x)
    y.float().sum().backward()
    del net, x, y
    torch.cuda.empty_cache()
    return "bf16 ok"


@check("5. pinned memory 分配（DataLoader 用）")
def _(_dev):
    t = torch.empty(256, 3, 224, 224, pin_memory=True)
    del t
    return "pinned ok"


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用，诊断脚本需要在有 GPU 的机器上运行")
        sys.exit(1)
    dev = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}  |  torch {torch.__version__}")
    print(f"显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
    for name, fn in CHECKS:
        free0 = torch.cuda.mem_get_info()[0] / 1024**3
        try:
            msg = fn(dev)
            free1 = torch.cuda.mem_get_info()[0] / 1024**3
            print(f"PASS  {name}  [{msg}]  剩余显存 {free1:.1f}G")
        except Exception as e:
            free1 = torch.cuda.mem_get_info()[0] / 1024**3
            print(f"FAIL  {name}  [剩余显存 {free1:.1f}G]")
            print(f"      {type(e).__name__}: {e}")
            break


if __name__ == "__main__":
    main()
