"""
C: RKNN 推理验证
=================
运行环境: Linux VM (192.168.239.129)
验证:    加载 RKNN 模型，用一张 640x640 测试图跑推理，确认输出正确

用法:
  python C_validate.py                        # 默认验证 INT8 模型
  python C_validate.py --model fp16           # 验证 FP16 模型
  python C_validate.py --model official       # 验证官方 DFL 模型
"""

import os
import sys
import argparse
import numpy as np
import cv2
from rknn.api import RKNN

# ============================================================
# 路径配置
# ============================================================
WORK_DIR   = "/home/softs/goat_model_convert"
TEST_IMAGE = f"{WORK_DIR}/test.jpg"

MODEL_PATHS = {
    "int8":     f"{WORK_DIR}/rknn_output/GoatPose-v8s-kpt19-sym-int8.rknn",
    "fp16":     f"{WORK_DIR}/rknn_output/GoatPose-v8s-kpt19-sym-fp16.rknn",
    "official": f"{WORK_DIR}/rknn_output/GoatPose-v8s-kpt19-sym-official.rknn",
}

RKNN_CONFIG = {
    "mean_values": [[0, 0, 0]],
    "std_values": [[255, 255, 255]],
    "target_platform": "rk3588",
}

OUTPUT_NAMES = ["reg1", "cls1", "reg2", "cls2", "reg3", "cls3",
                "ps1", "ps2", "ps3"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["int8", "fp16", "official"],
                        default="int8", help="要验证的模型")
    args = parser.parse_args()

    rknn_path = MODEL_PATHS[args.model]

    # ---- 检查文件 ----
    if not os.path.exists(rknn_path):
        print(f"[C] ❌ RKNN 文件不存在: {rknn_path}")
        print("[C]    请先运行 A2_onnx2rknn.py 生成 RKNN 模型")
        sys.exit(1)
    if not os.path.exists(TEST_IMAGE):
        print(f"[C] ⚠️ 测试图片不存在: {TEST_IMAGE}")
        print("[C]    使用随机数据做推理测试...")
        img = np.random.randn(1, 640, 640, 3).astype(np.float32)
    else:
        # ---- 预处理图片 ----
        print(f"[C] 加载测试图片: {TEST_IMAGE}")
        orig_img = cv2.imread(TEST_IMAGE)
        img_h, img_w = orig_img.shape[:2]
        print(f"[C] 原始尺寸: {img_w}x{img_h}")

        img = cv2.resize(orig_img, (640, 640), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.expand_dims(img, 0).astype(np.float32)

    print(f"[C] 输入 shape: {img.shape}, dtype: {img.dtype}")

    # ---- RKNN 推理 ----
    rknn = RKNN(verbose=True)

    print("[C] --> Config model")
    rknn.config(**RKNN_CONFIG)
    print("[C] done")

    print(f"[C] --> Loading RKNN: {rknn_path}")
    ret = rknn.load_rknn(rknn_path)
    if ret != 0:
        print(f"[C] ❌ Load RKNN failed! ret={ret}")
        sys.exit(ret)
    print("[C] done")

    print("[C] --> Init runtime")
    ret = rknn.init_runtime()
    if ret != 0:
        print(f"[C] ❌ Init runtime failed! ret={ret}")
        sys.exit(ret)
    print("[C] done")

    print("[C] --> Running inference")
    outputs = rknn.inference(inputs=[img])
    print("[C] done")

    # ---- 输出结果 ----
    print(f"\n[C] ======== 推理结果 ========")
    print(f"[C] 输出张量数量: {len(outputs)}")
    for i, o in enumerate(outputs):
        name = OUTPUT_NAMES[i] if i < len(OUTPUT_NAMES) else f"output{i}"
        print(f"  [{i}] {name}: shape={o.shape}, dtype={o.dtype}, "
              f"min={o.min():.4f}, max={o.max():.4f}, mean={o.mean():.4f}")

    # ---- 快速校验 ----
    print(f"\n[C] ======== 快速校验 ========")
    if len(outputs) == 9:
        print(f"[C] ✅ 9 路输出正确")
    elif args.model == "official":
        print(f"[C] ℹ️ 官方模型输出 {len(outputs)} 路 (与 9 路不同是正常的)")
    else:
        print(f"[C] ⚠️ 期望 9 路输出, 实际 {len(outputs)} 路")

    has_nan = False
    for i, o in enumerate(outputs):
        if np.any(np.isnan(o)):
            print(f"[C] ⚠️ 输出 [{i}] 包含 NaN!")
            has_nan = True
        if np.any(np.isinf(o)):
            print(f"[C] ⚠️ 输出 [{i}] 包含 Inf!")
            has_nan = True

    if not has_nan:
        print(f"[C] ✅ 所有输出无 NaN/Inf")

    print(f"[C] ✅ 验证完成")

    rknn.release()


if __name__ == "__main__":
    main()
