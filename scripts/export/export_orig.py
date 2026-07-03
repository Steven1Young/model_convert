"""PT → ONNX (官方 ultralytics, 保留 DFL, 论文对照)"""
import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config

from ultralytics import YOLO

ONNX_PATH = config.MODELS / "GoatPose-v8s-kpt19-orig-fp32.onnx"


def main():
    print(f"[export_orig] PT: {config.PT_MODEL}")

    if not config.PT_MODEL.exists():
        print(f"[export_orig] PT 不存在: {config.PT_MODEL}")
        sys.exit(1)

    model = YOLO(str(config.PT_MODEL))

    print(f"[export_orig] 导出 ONNX (opset={config.ONNX_OPSET})...")
    model.export(format="onnx", imgsz=config.IMGSZ, simplify=config.ONNX_SIMPLIFY, opset=config.ONNX_OPSET)

    default_onnx = config.PT_MODEL.with_suffix(".onnx")
    if default_onnx.exists() and default_onnx.resolve() != ONNX_PATH.resolve():
        import shutil
        shutil.move(str(default_onnx), str(ONNX_PATH))
        print(f"[export_orig] ONNX -> {ONNX_PATH}")

    # 验证 DFL 算子
    print(f"\n[export_orig] ====== DFL 检查 ======")
    import onnx
    m = onnx.load(str(ONNX_PATH))
    dfl_ops = [n.op_type for n in m.graph.node if "Softmax" in n.op_type or "TopK" in n.op_type]
    print(f"[export_orig] DFL 算子: {dfl_ops}")

    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]
    print(f"[export_orig] 输出: {len(outputs)} 个")
    for name, shape in outputs:
        print(f"  {name}: {shape}")
    print(f"[export_orig] {'OK (DFL保留)' if dfl_ops else 'WARN (DFL可能被优化掉)'}")


if __name__ == "__main__":
    main()
    return all_ok
