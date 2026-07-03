"""
B3: 官方 ONNX (保留 DFL) → RKNN 尝试转换
==========================================
运行环境: Linux VM (192.168.239.129)
目的:    论文对照证据 — 记录转换是否成功/失败，以及具体错误信息

输出:
  - B3_conversion_log.txt   完整转换日志
  - 如果成功: GoatPose-v8s-kpt19-sym-official.rknn
"""

import os
import sys
import traceback
from datetime import datetime
from rknn.api import RKNN

# ============================================================
# 路径配置
# ============================================================
WORK_DIR      = "/home/softs/goat_model_convert"
ONNX_PATH     = f"{WORK_DIR}/onnx_output/GoatPose-v8s-kpt19-sym-fp32-official.onnx"
RKNN_PATH     = f"{WORK_DIR}/rknn_output/GoatPose-v8s-kpt19-sym-official.rknn"
DATASET_TXT   = f"{WORK_DIR}/dataset.txt"
LOG_PATH      = f"{WORK_DIR}/B3_conversion_log.txt"

RKNN_CONFIG = {
    "mean_values": [[0, 0, 0]],
    "std_values": [[255, 255, 255]],
    "quantized_algorithm": "normal",
    "quantized_method": "channel",
    "target_platform": "rk3588",
}


class LogCapture:
    """同时输出到终端和日志文件"""
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    os.makedirs(os.path.dirname(RKNN_PATH), exist_ok=True)

    # 重定向输出到日志文件
    sys.stdout = LogCapture(LOG_PATH)

    print(f"[B3] ======== 官方 ONNX → RKNN 尝试转换 ========")
    print(f"[B3] 时间: {datetime.now()}")
    print(f"[B3] ONNX: {ONNX_PATH}")
    print(f"[B3] RKNN: {RKNN_PATH}")
    print()

    if not os.path.exists(ONNX_PATH):
        print(f"[B3] ❌ ONNX 文件不存在: {ONNX_PATH}")
        print("[B3]    请先运行 B1_pt2onnx_orig.py 生成官方 ONNX")
        sys.stdout.log.close()
        sys.stdout = sys.stdout.terminal
        sys.exit(1)

    rknn = RKNN(verbose=True)

    try:
        # --- Config ---
        print("[B3] --> Config model")
        rknn.config(**RKNN_CONFIG)
        print("[B3] done")

        # --- Load ONNX ---
        print("[B3] --> Loading ONNX (不指定 outputs, 使用默认)")
        ret = rknn.load_onnx(model=ONNX_PATH)
        if ret != 0:
            print(f"[B3] ❌ Load ONNX failed! ret={ret}")
        else:
            print("[B3] ✅ Load ONNX 成功")
        print("[B3] done")

        # --- Build ---
        print("[B3] --> Building model (INT8 quantization)")
        if os.path.exists(DATASET_TXT):
            ret = rknn.build(do_quantization=True, dataset=DATASET_TXT,
                             rknn_batch_size=1)
        else:
            print("[B3] ⚠️ 校准集不存在，尝试 FP16 构建")
            ret = rknn.build(do_quantization=False, rknn_batch_size=1)

        if ret != 0:
            print(f"[B3] ❌ Build failed! ret={ret}")
        else:
            print("[B3] ✅ Build 成功!")

        # --- Accuracy Analysis ---
        print("\n[B3] --> Accuracy Analysis (检查 Fallback 算子)")
        try:
            analysis = rknn.accuracy_analysis()
            print(f"[B3] Accuracy Analysis 结果:\n{analysis}")
        except Exception as e:
            print(f"[B3] Accuracy Analysis 失败: {e}")

        # --- Export ---
        print(f"\n[B3] --> Exporting RKNN")
        ret = rknn.export_rknn(RKNN_PATH)
        if ret != 0:
            print(f"[B3] ❌ Export failed! ret={ret}")
        else:
            size_mb = os.path.getsize(RKNN_PATH) / (1024 * 1024)
            print(f"[B3] ✅ RKNN 已导出: {RKNN_PATH} ({size_mb:.1f} MB)")

        # --- Init Runtime ---
        print("\n[B3] --> 尝试 init_runtime()")
        ret = rknn.init_runtime()
        if ret != 0:
            print(f"[B3] ❌ Init runtime failed! ret={ret}")
            print("[B3]    结论: 官方 DFL 模型无法在 RK3588 上运行")
        else:
            print("[B3] ✅ Init runtime 成功! 官方 DFL 模型可运行")
            print("[B3]    结论: 新工具链可能已修复 DFL 兼容性问题")
            # 尝试查看输出结构
            try:
                import numpy as np
                dummy = np.random.randn(1, 640, 640, 3).astype(np.float32)
                outputs = rknn.inference(inputs=[dummy])
                print(f"\n[B3] 输出张量数量: {len(outputs)}")
                for i, o in enumerate(outputs):
                    print(f"  [{i}] shape={o.shape}, dtype={o.dtype}")
            except Exception as e:
                print(f"[B3] 推理测试失败: {e}")

    except Exception as e:
        print(f"\n[B3] ❌ 捕获异常:")
        traceback.print_exc()

    finally:
        rknn.release()
        print(f"\n[B3] ======== 日志已保存到: {LOG_PATH} ========")
        sys.stdout.log.close()
        sys.stdout = sys.stdout.terminal


if __name__ == "__main__":
    main()
