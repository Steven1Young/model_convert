"""RK3588 RKNN 模型测速 (SSH → 开发板)
用法: python scripts/bench/bench_rknn.py --model GoatPose-v8s-kpt19-sym-int8.rknn
      python scripts/bench/bench_rknn.py --model GoatPose-v8s-kpt19-sym-fp16.rknn
"""
import sys, subprocess, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config

RKNN_BOARD = f"{config.BOARD_DIR}/build"


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="rknn 文件名, 如 GoatPose-v8s-kpt19-sym-int8.rknn")
    parser.add_argument("--img", default=None, help="测试图路径 (默认用 data/test.jpg)")
    parser.add_argument("--kpt", type=int, default=19)
    args = parser.parse_args()

    rknn_name = args.model
    rknn_local = config.MODELS / rknn_name
    rknn_remote = f"{RKNN_BOARD}/{rknn_name}"
    img_local = Path(args.img) if args.img else config.DATA / "test.jpg"
    img_remote = f"{RKNN_BOARD}/test.jpg"

    # 1. 推送模型和图片到开发板
    print(f"[bench_rknn] scp {rknn_name} -> {config.BOARD_HOST}")
    r = run(f'scp "{rknn_local}" {config.BOARD_HOST}:{rknn_remote}')
    if r.returncode != 0:
        print(f"❌ scp 失败: {r.stderr}")
        return

    if not args.img:
        print(f"[bench_rknn] scp test.jpg -> {config.BOARD_HOST}")
        r = run(f'scp "{img_local}" {config.BOARD_HOST}:{img_remote}')
        if r.returncode != 0:
            print(f"⚠️ 无测试图, 跳过: {r.stderr}")

    # 2. SSH 运行 benchmark
    kpt = args.kpt
    print(f"[bench_rknn] 运行 benchmark (warmup=10, loops=1000)...")

    remote_cmd = f"cd {RKNN_BOARD} && chmod +x ./benchmark && ./benchmark {rknn_name} test.jpg {kpt}"
    r = run(f"ssh {config.BOARD_HOST} \"{remote_cmd}\"")

    if r.returncode != 0:
        print(f"[bench_rknn] stderr: {r.stderr}")

    # 3. 解析输出
    output = r.stdout
    print(output)

    # 提取时延和 FPS
    pre_ms = npu_ms = post_ms = fps = None
    for line in output.split("\n"):
        if "Pre" in line and "ms" in line:
            try:
                pre_ms = float(line.split(":")[-1].strip().replace("ms", ""))
            except Exception:
                pass
        if "NPU" in line and "ms" in line:
            try:
                npu_ms = float(line.split(":")[-1].strip().replace("ms", ""))
            except Exception:
                pass
        if "Post" in line and "ms" in line:
            try:
                post_ms = float(line.split(":")[-1].strip().replace("ms", ""))
            except Exception:
                pass
        if "FPS" in line:
            try:
                fps = float(line.split(":")[-1].strip())
            except Exception:
                pass

    precision = "INT8" if "int8" in rknn_name.lower() else "FP16"

    print(f"\n{'='*50}")
    print(f"  {precision} RKNN | RK3588 NPU")
    if pre_ms:
        print(f"  Preprocess: {pre_ms:.2f} ms")
    if npu_ms:
        print(f"  NPU:        {npu_ms:.2f} ms")
    if post_ms:
        print(f"  Postprocess:{post_ms:.2f} ms")
    total = (pre_ms or 0) + (npu_ms or 0) + (post_ms or 0)
    print(f"  Total:      {total:.2f} ms")
    if fps:
        print(f"  FPS:        {fps:.1f}")
    print(f"{'='*50}")

    # 4. 保存结果
    suffix = "int8" if "int8" in rknn_name.lower() else "fp16"
    out = config.RESULTS / f"speed_{suffix}.txt"
    with open(out, "w") as f:
        f.write(f"model: {rknn_name}\n")
        f.write(f"platform: RK3588 NPU\n")
        f.write(f"precision: {precision}\n")
        f.write(f"pre_ms: {pre_ms}\n")
        f.write(f"npu_ms: {npu_ms}\n")
        f.write(f"post_ms: {post_ms}\n")
        f.write(f"total_ms: {total:.2f}\n")
        f.write(f"fps: {fps}\n")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
