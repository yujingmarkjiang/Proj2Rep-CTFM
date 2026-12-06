"""Eight-rank real-Qwen LoRA execution check; never overwrites trained assets."""
from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.distributed as dist
from llm_pilot import ROOT, collate, encode
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/environment/qwen_8gpu_training.json",
    )
    args = parser.parse_args()
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    try:
        world = dist.get_world_size()
        if world != 8:
            raise ValueError("This check requires exactly eight ranks")
        torch.manual_seed(20261114 + rank)
        cfg = json.loads((ROOT / "configs/llm_pilot.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / cfg["base_model"], local_files_only=True, trust_remote_code=False
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        cfg["pad_token_id"] = tokenizer.pad_token_id
        rows = [json.loads(x) for x in (ROOT / cfg["data_dir"] / "train.jsonl").read_text().splitlines()]
        examples = [encode(rows[rank * 2 + j], tokenizer, cfg) for j in range(2)]
        batch = {k: v.to(device) for k, v in collate(examples, tokenizer.pad_token_id).items()}
        base = AutoModelForCausalLM.from_pretrained(
            ROOT / cfg["base_model"], dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=True, trust_remote_code=False,
        ).to(device)
        model = PeftModel.from_pretrained(
            base, ROOT / "checkpoints/llm_pilot/best_adapter", is_trainable=True,
            local_files_only=True,
        )
        model.config.use_cache = False
        ddp = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)
        trained = [p for p in ddp.parameters() if p.requires_grad]
        initial = [p.detach().clone() for p in trained]
        optimizer = torch.optim.AdamW(trained, lr=1e-5)
        losses = []
        ddp.train()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ddp(**batch, use_cache=False).loss
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite training loss")
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in trained):
                raise ValueError("Missing or nonfinite LoRA gradient")
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
            losses.append(loss.item())
        changed = sum(not torch.equal(a, b.detach()) for a, b in zip(initial, trained, strict=True))
        if changed == 0:
            raise ValueError("No LoRA parameter updates")
        for p in trained:
            reference = p.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(reference, p.detach()):
                raise ValueError("LoRA parameters differ across ranks")
        local_report = {
            "rank": rank, "local_device": local, "gpu": torch.cuda.get_device_name(local),
            "optimizer_steps": 2, "losses": losses,
            "changed_lora_tensors": changed,
            "trainable_parameters": sum(p.numel() for p in trained),
            "finite_gradients": True, "parameters_match_rank0": True,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(local),
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, local_report)
        if rank == 0:
            report = {
                "status": "passed", "created_utc": datetime.now(UTC).isoformat(),
                "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "world_size": world, "backend": dist.get_backend(),
                "model": "Qwen/Qwen3-1.7B with the trained public-pilot LoRA adapter",
                "training_data": "Sixteen public training examples; answer-only loss",
                "saved_checkpoint_modified": False,
                "scope": "Real-model eight-GPU BF16/DDP/AdamW execution verification; no clinical or new evaluation claim",
                "ranks": gathered,
            }
            path = args.output
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
