# GoatPose — 山羊姿态估计模型工程

基于 YOLOv8-pose 的山羊关键点检测（19 点），覆盖从 PT 导出到 RK3588 部署的完整流水线。
统一代码仓库、统一评估标准、统一命名规范。

## 背景

### 为什么改 DFL → 1×1 Conv（9 路输出）

YOLOv8-pose 原版 Detect 头使用 DFL 对 bbox 回归做离散化解码，
包含 `Softmax`、`TopK` 等算子。RK3588 NPU 的 RKNN 工具链对这些算子支持有限。

**解决方案**：训练后替换 DFL 为 `nn.Conv2d(16, 1, 1)`（固定权重 [0..15]），
导出 9 路原始输出（reg×3 + cls×3 + ps×3），
后处理由 C++ 在开发板端完成。ONNX 完全由 Conv、Sigmoid、Mul 等 NPU 友好算子构成。

### 关于官方 DFL 版 ONNX

保留 DFL 的原版 ONNX 仅用于论文对照。
该 ONNX 不参与实际部署。

## 架构

```
PC (Win)  ──scp──→  VM (Ubuntu)  ──scp──→  RK3588 开发板
 PT→ONNX              ONNX→RKNN             RKNN推理+评估+测速
```

所有代码集中在 `model_convert/`，通过 SSH 推送远程执行。

## 目录

```
model_convert/
├── config.py                    ← 全局配置（路径、SSH、模型参数）
├── README.md                    ← 本文档
├── PROGRESS.md                  ← 进度跟踪 + 实验记录
├── .gitignore
├── models/                      ← 模型产物
│   └── registry.yaml            ← 登记册（新模型必须登记）
├── data/                        ← 测试图、校准集、临时 GT/pred
├── scripts/
│   ├── export/                  ← ① PT → ONNX
│   ├── convert/                 ← ② ONNX → RKNN (在 VM 执行)
│   ├── eval/                    ← ③ 评估（compute_oks.py 为唯一标准）
│   └── bench/                   ← ④ 测速
├── remote/                      ← 推送到远程的文件镜像
└── results/                     ← 精度/速度结果
```

## 流水线

| 步骤 | 命令 | 产物 |
|------|------|------|
| ① 导出 | `python scripts/export/export_9out.py` | `models/*.onnx` |
| ② 转换 | scp onnx → VM → `convert_rknn.py` | `models/*.rknn` |
| ③ 推理 | scp rknn → 开发板 → `./benchmark` | `pred.json` |
| ④ 评估 | `python scripts/eval/compute_oks.py` | mAP |
| ⑤ 测速 | `bench_pt.py` / `bench_rknn.py` | FPS |

## 模型命名

```
{Project}-{Arch}-{Task}-{Mod}-{Precision}
```

示例：`GoatPose-v8s-kpt19-sym-int8.rknn`

## 评估标准

| 项目 | 标准 |
|------|------|
| 工具 | pycocotools COCOeval |
| 指标 | OKS mAP @ 0.50:0.95 |
| sigmas | uniform 0.05 × 19 |
| 评估脚本 | `scripts/eval/compute_oks.py`（PT/INT8/FP16 共用） |

## 环境

| 机器 | IP | 用途 |
|------|-----|------|
| PC | localhost | 训练、PT→ONNX、评估 |
| 虚拟机 | 192.168.239.129 | ONNX→RKNN |
| 开发板 | 192.168.1.101 | RKNN 推理+评估 |

Python: `py3.10`（官方）/ `py3.10_backup`（修改版 ultralytics）
SSH 已配置免密登录。

## 常见问题

**导出报错 `'Pose' object has no attribute 'conv1x1'`**
`export_9out.py` 已自动注入 conv1x1。

**导出报错 `Parent directory weights does not exist`**
运行目录下 `mkdir weights` 即可。

**pycocotools vs ultralytics val() 结果不同**
以 pycocotools 结果为准（与 RK3588 一致）。
