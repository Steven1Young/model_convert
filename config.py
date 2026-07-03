"""
GoatPose 模型工程 — 统一配置
=============================
用法:  import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); import config
"""
from pathlib import Path

# ============================================================
# 路径
# ============================================================
ROOT      = Path(__file__).resolve().parent
MODELS    = ROOT / "models"
DATA      = ROOT / "data"
RESULTS   = ROOT / "results"
SCRIPTS   = ROOT / "scripts"
REMOTE    = ROOT / "remote"

PT_MODEL             = Path(r"E:\goatTraining\runs\baseline_v8s_batch40_final\weights\best.pt")
DATA_YAML            = Path(r"E:\goatTraining\yoloTrainSrc\865+748\data.yaml")
ULTRALYTICS_MODIFIED = Path(r"E:\goatTraining\yoloTrainSrc\ultralytics")

VM_HOST    = "root@192.168.239.129"
VM_DIR     = "/home/softs/convertRknnToOnnx"
BOARD_HOST = "root@192.168.1.101"
BOARD_DIR  = "/home/softs/benchmark/GoatPose_Benchmark"

# ============================================================
# 模型参数
# ============================================================
NC = 1
KPT_SHAPE = [19, 3]
IMGSZ = 640
ONNX_OPSET = 12
ONNX_SIMPLIFY = True

# ============================================================
# RKNN 转换参数
# ============================================================
RKNN_PLATFORM     = "rk3588"
RKNN_MEAN_VALUES  = [[0, 0, 0]]
RKNN_STD_VALUES   = [[255, 255, 255]]
RKNN_OUTPUT_NAMES = ["reg1","cls1","reg2","cls2","reg3","cls3","ps1","ps2","ps3"]

# ============================================================
# 评估参数
# ============================================================
OKS_SIGMAS = [0.05] * 19
