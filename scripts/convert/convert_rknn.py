"""
A2: ONNX → RKNN (9路输出, INT8 + FP16)
========================================
运行环境: Linux VM (192.168.239.129)
依赖:    rknn-toolkit2, numpy, cv2
参考:    /home/softs/convertRknnToOnnx/convert_rknn.py

用法:
  python A2_onnx2rknn.py --mode int8   # INT8 量化
  python A2_onnx2rknn.py --mode fp16   # FP16 (不量化)
  python A2_onnx2rknn.py --mode both   # 两个都生成
"""

import os
import sys
import argparse
import numpy as np
from rknn.api import RKNN

# ============================================================
# 路径配置 (Linux VM)
# ============================================================
WORK_DIR    = "/home/softs/goat_model_convert"
ONNX_PATH   = f"{WORK_DIR}/onnx_output/GoatPose-v8s-kpt19-sym-fp32.onnx"
RKNN_DIR    = f"{WORK_DIR}/rknn_output"
DATASET_TXT = f"{WORK_DIR}/dataset.txt"

# 9 路输出节点名 (必须与 ONNX 模型输出一致)
OUTPUT_NAMES = ["reg1", "cls1", "reg2", "cls2", "reg3", "cls3",
                "ps1", "ps2", "ps3"]

# RKNN 配置
RKNN_CONFIG = {
    "mean_values": [[0, 0, 0]],
    "std_values": [[255, 255, 255]],
    "quantized_algorithm": "normal",
    "quantized_method": "channel",
    "target_platform": "rk3588",
}


def build_rknn(mode: str) -> str:
    """
    mode: "int8" | "fp16"
    returns: rknn 文件路径
    """
    do_quant = (mode == "int8")
    suffix = "int8" if do_quant else "fp16"
    rknn_path = f"{RKNN_DIR}/GoatPose-v8s-kpt19-sym-{suffix}.rknn"

    print(f"\n{'='*60}")
    print(f"[A2] 模式: {mode.upper()}")
    print(f"[A2] ONNX : {ONNX_PATH}")
    print(f"[A2] RKNN : {rknn_path}")
    print(f"{'='*60}")

    rknn = RKNN(verbose=True)

    # --- Config ---
    print("[A2] --> Config model")
    rknn.config(**RKNN_CONFIG)
    print("[A2] done")

    # --- Load ONNX ---
    print(f"[A2] --> Loading ONNX (outputs={OUTPUT_NAMES})")
    ret = rknn.load_onnx(model=ONNX_PATH, outputs=OUTPUT_NAMES)
    if ret != 0:
        print(f"[A2] ❌ Load ONNX failed! ret={ret}")
        sys.exit(ret)
    print("[A2] done")

    # --- Build ---
    print(f"[A2] --> Building model (quantization={do_quant})")
    if do_quant:
        if not os.path.exists(DATASET_TXT):
            print(f"[A2] ❌ 校准集不存在: {DATASET_TXT}")
            print("[A2]    请从训练集随机抽取 50-100 张图，写入 dataset.txt")
            sys.exit(1)
        ret = rknn.build(do_quantization=True, dataset=DATASET_TXT,
                         rknn_batch_size=1)
    else:
        ret = rknn.build(do_quantization=False, rknn_batch_size=1)

    if ret != 0:
        print(f"[A2] ❌ Build failed! ret={ret}")
        sys.exit(ret)
    print("[A2] done")

    # --- Export RKNN ---
    print(f"[A2] --> Exporting RKNN")
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print(f"[A2] ❌ Export failed! ret={ret}")
        sys.exit(ret)
    print(f"[A2] ✅ RKNN 已导出: {rknn_path}")

    rknn.release()
    return rknn_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["int8", "fp16", "both"],
                        default="both", help="量化模式")
    args = parser.parse_args()

    os.makedirs(RKNN_DIR, exist_ok=True)

    if not os.path.exists(ONNX_PATH):
        print(f"[A2] ❌ ONNX 文件不存在: {ONNX_PATH}")
        print("[A2]    请先从 Windows 拷贝 ONNX 到 Linux VM")
        sys.exit(1)

    modes = ["int8", "fp16"] if args.mode == "both" else [args.mode]

    results = {}
    for m in modes:
        results[m] = build_rknn(m)

    print(f"\n[A2] ======== 产物清单 ========")
    for m, path in results.items():
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  [{m.upper()}] {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
