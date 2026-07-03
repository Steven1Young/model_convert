"""PC GPU PT 模型测速 (用官方 ultralytics, 测的是模型推理速度, 和导出格式无关)"""
import sys, time, os
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config

# 注意: 测速用官方 ultralytics (py3.10), 不用修改版, 推理速度一样
from ultralytics import YOLO

WARMUP = 10
LOOPS  = 200


def main():
    os.makedirs("weights", exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[bench_pt] 设备: {device}, 模型: {config.PT_MODEL.name}")

    model = YOLO(str(config.PT_MODEL))
    dummy = np.random.randint(0, 255, (config.IMGSZ, config.IMGSZ, 3), dtype=np.uint8)

    # warmup
    for _ in range(WARMUP):
        model(dummy, verbose=False)[0]

    # 测速
    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.perf_counter()
    for _ in range(LOOPS):
        model(dummy, verbose=False)[0]
    torch.cuda.synchronize() if device == "cuda" else None
    elapsed = time.perf_counter() - t0

    ms = elapsed / LOOPS * 1000
    fps = LOOPS / elapsed

    print(f"\n{'='*40}")
    print(f"  PT FP32 | {device}")
    print(f"  Latency: {ms:.2f} ms")
    print(f"  FPS:     {fps:.1f}")
    print(f"{'='*40}")

    out = config.RESULTS / "speed_pt.txt"
    with open(out, "w") as f:
        f.write(f"model: {config.PT_MODEL.name}\n")
        f.write(f"platform: PC ({device})\n")
        f.write(f"precision: FP32\n")
        f.write(f"latency_ms: {ms:.2f}\n")
        f.write(f"fps: {fps:.1f}\n")
        f.write(f"warmup: {WARMUP}, loops: {LOOPS}\n")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
