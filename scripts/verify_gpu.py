"""Small, real GPU forward/backward and NCCL checks. No clinical model claims."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


def check_device(index: int) -> dict:
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    torch.manual_seed(17)
    net = nn.Sequential(
        nn.Conv3d(1, 8, 3, padding=1), nn.GELU(),
        nn.Conv3d(8, 4, 3, padding=1), nn.AdaptiveAvgPool3d(1),
    ).to(device)
    x = torch.randn(2, 1, 24, 24, 24, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x)
        q = torch.randn(2, 4, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        attention = F.scaled_dot_product_attention(q, q, q)
        loss = out.float().square().mean() + attention.float().square().mean()
    loss.backward()
    torch.cuda.synchronize(index)
    assert torch.isfinite(loss).item(), "Nonfinite loss"
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters())
    assert q.grad is not None and torch.isfinite(q.grad).all().item()
    assert torch.cuda.is_bf16_supported(), "BF16 unavailable"
    props = torch.cuda.get_device_properties(index)
    result = {
        "index": index, "name": props.name,
        "compute_capability": list(torch.cuda.get_device_capability(index)),
        "total_memory_bytes": props.total_memory,
        "bf16_conv3d_forward_backward": "passed",
        "bf16_attention_forward_backward": "passed",
        "loss": loss.item(),
    }
    del net, x, out, q, attention, loss
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/environment/gpu_smoke.json"))
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA unavailable in this interpreter"
    result = {
        "created_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "compiled_architectures": torch.cuda.get_arch_list(),
        "visible_gpus": torch.cuda.device_count(),
    }
    if args.distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        try:
            rank, world = dist.get_rank(), dist.get_world_size()
            device_result = check_device(local_rank)
            model = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.GELU(),
                                  nn.Conv3d(8, 4, 3, padding=1), nn.AdaptiveAvgPool3d(1),
                                  nn.Flatten(), nn.Linear(4, 1)).cuda(local_rank)
            ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
            optimizer = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
            initial = next(ddp.parameters()).detach().clone()
            losses = []
            for step in range(5):
                optimizer.zero_grad(set_to_none=True)
                inputs = torch.randn(2, 1, 24, 24, 24, device=f"cuda:{local_rank}")
                targets = torch.tensor([[0.2], [0.4]], device=f"cuda:{local_rank}")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = ddp(inputs)
                    loss = F.mse_loss(prediction.float(), targets)
                loss.backward()
                assert torch.isfinite(loss).item()
                assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in ddp.parameters())
                optimizer.step()
                losses.append(loss.item())
            assert not torch.equal(initial, next(ddp.parameters()).detach()), "Optimizer did not update weights"
            
            for parameter in ddp.parameters():
                reference = parameter.detach().clone()
                dist.broadcast(reference, src=0)
                assert torch.equal(reference, parameter.detach()), "DDP weights diverged across ranks"
            device_result.update(optimizer_steps=5, synthetic_training_losses=losses,
                                 synchronized_parameters="passed")
            tensor = torch.tensor([rank + 1.0], device=f"cuda:{local_rank}")
            dist.all_reduce(tensor)
            assert tensor.item() == world * (world + 1) / 2
            gathered = [None] * world
            dist.all_gather_object(gathered, device_result)
            result.update(nccl_version=list(torch.cuda.nccl.version()), world_size=world,
                          nccl_all_reduce="passed", ddp_training="passed", devices=gathered,
                          scope="Synthetic engineering smoke test; not clinical model training")
            if rank != 0:
                return
        finally:
            dist.destroy_process_group()
    else:
        result["devices"] = [check_device(i) for i in range(torch.cuda.device_count())]
        result["packages"] = {}
        for name in ["monai", "torchvision", "transformers", "accelerate", "timm", "safetensors",
                     "numpy", "scipy", "pandas", "sklearn", "nibabel", "pydicom", "SimpleITK"]:
            module = importlib.import_module(name)
            result["packages"][name] = getattr(module, "__version__", "imported")
        result["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

