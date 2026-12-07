"""GPU cost of one training step for each strategy k, on synthetic batches (no dataset needed).

In a real run the 2 Colab CPUs decoding video are often the bottleneck, which hides the compute
difference between strategies. Random tensors of the real input shape remove that factor, so
this measures only what unfreezing k blocks costs the GPU (time and memory).

    python benchmark.py                       # k = 0 1 2, batch size and AMP from the config
    python benchmark.py --ks 0 1 2 --steps 30
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from train import amp_setup
from vcop.model import apply_strategy, build_model, count_parameters, param_groups
from vcop.utils import env_info, load_config, seed_everything


def bench_strategy(cfg, k, device, steps, warmup):
    amp_dtype, use_scaler = amp_setup(device)
    cuda = device.type == "cuda"
    model = apply_strategy(build_model(cfg), k).to(device).train()
    params = count_parameters(model)
    optimizer = torch.optim.AdamW(param_groups(model, cfg))
    scaler = torch.amp.GradScaler(enabled=use_scaler)
    trainable = [p for p in model.parameters() if p.requires_grad]

    bs, t, size = cfg["batch_size"], cfg["num_frames"], cfg["image_size"]
    x = torch.randn(bs, t, 3, size, size, device=device)
    y = torch.randint(len(cfg["classes"]), (bs,), device=device)

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warmup + steps):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            logits = model(pixel_values=x).logits
        loss = F.cross_entropy(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        if i >= warmup:  # the first steps include cuDNN/allocator warm-up
            times.append(time.perf_counter() - t0)

    mean_s = sum(times) / len(times)
    result = {
        "trainable": params["trainable"], "total": params["total"],
        "step_ms": round(mean_s * 1000, 1),
        "step_ms_min": round(min(times) * 1000, 1),
        "clips_per_s": round(bs / mean_s, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
    }
    del model, optimizer, scaler, x, y, logits, loss
    gc.collect()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. batch_size=4")
    ap.add_argument("--ks", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=20, help="timed steps per strategy")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: no GPU found; these timings are not representative of the Colab runs.")

    results = {}
    for k in args.ks:
        results[str(k)] = bench_strategy(cfg, k, device, args.steps, args.warmup)
        print(f"k={k}: {results[str(k)]}")

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(
        {"env": env_info(), "batch_size": cfg["batch_size"], "num_frames": cfg["num_frames"],
         "steps": args.steps, "warmup": args.warmup, "results": results}, indent=2))
    print(f"-> {out / 'benchmark.json'}")


if __name__ == "__main__":
    main()
