"""PT → ONNX (修改版 ultralytics, 9路输出)"""
import sys, os
from pathlib import Path

# ---- 让子目录脚本能 import 根目录的 config ----
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config

# ---- 注入修改版 ultralytics ----
sys.path.insert(0, str(config.ULTRALYTICS_MODIFIED))
print(f"[export_9out] 修改版 ultralytics: {config.ULTRALYTICS_MODIFIED}")

from ultralytics import YOLO

ONNX_PATH = config.MODELS / "GoatPose-v8s-kpt19-sym-fp32.onnx"


def main():
    os.makedirs("weights", exist_ok=True)
    print(f"[export_9out] PT: {config.PT_MODEL}")

    model = YOLO(str(config.PT_MODEL))

    # 注入 conv1x1 (best.pt 训练时不含此修改)
    import torch, torch.nn as nn
    from ultralytics.nn.modules.head import Detect, Pose
    for m in model.model.modules():
        if isinstance(m, (Detect, Pose)) and not hasattr(m, 'conv1x1'):
            m.conv1x1 = nn.Conv2d(16, 1, 1, bias=False).requires_grad_(False)
            xx = torch.arange(16, dtype=torch.float)
            m.conv1x1.weight.data[:] = nn.Parameter(xx.view(1, 16, 1, 1))
            print(f"[export_9out] conv1x1 injected -> {type(m).__name__}")

    print(f"[export_9out] 导出 ONNX (opset={config.ONNX_OPSET})...")
    model.export(format="onnx", imgsz=config.IMGSZ, simplify=config.ONNX_SIMPLIFY, opset=config.ONNX_OPSET)

    # ultralytics 导出默认放在 PT 同目录，移到 models/
    default_onnx = config.PT_MODEL.with_suffix(".onnx")
    if default_onnx.exists() and default_onnx.resolve() != ONNX_PATH.resolve():
        import shutil
        shutil.move(str(default_onnx), str(ONNX_PATH))
        print(f"[export_9out] ONNX -> {ONNX_PATH}")

    # 验证
    print(f"\n[export_9out] ====== 验证 ======")
    import onnx
    m = onnx.load(str(ONNX_PATH))
    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    print(f"[export_9out] 输出: {len(outputs)} 个")
    for i, (name, shape) in enumerate(outputs):
        print(f"  [{i}] {name}: {shape}")
    ok = len(outputs) == 9
    print(f"[export_9out] {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    main()
