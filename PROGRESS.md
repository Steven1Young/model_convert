# GoatPose 工程进度

> 更新日期: 2026-07-03

## 当前数据

### 精度 (mAP @ OKS=0.50:0.95, sigma=0.05, pycocotools)

| 模型 | mAP | 日期 |
|------|-----|------|
| PT FP32 (PC) | 0.589 | 07-03 |
| INT8 (RK3588) | — | 待测 |
| FP16 (RK3588) | — | 待测 |

### 速度 (640×640, batch=1)

| 模型 | 平台 | 时延 (ms) | FPS | 日期 |
|------|------|----------|-----|------|
| PT FP32 | PC GPU (RTX 5070) | 8.21 | 121.8 | 07-03 |
| INT8 | RK3588 NPU | — | — | 待测 |
| FP16 | RK3588 NPU | — | — | 待测 |

## 待办

- [ ] 虚拟机: sym-fp32.onnx → INT8 .rknn
- [ ] 虚拟机: sym-fp32.onnx → FP16 .rknn
- [ ] 开发板: INT8 推理 + compute_oks 评估 + 测速
- [ ] 开发板: FP16 推理 + compute_oks 评估 + 测速
- [ ] 填完 results/speed.md 精度-速度对照表

## 实验记录

### 2026-07-03
- 重构工程目录, 统一 config.py, 建立命名规范
- PT FP32 精度: mAP=0.589 (pycocotools, sigma=0.05)
- PT FP32 速度: 8.21ms / 121.8 FPS (RTX 5070)
- 导出: sym-fp32.onnx (9路), orig-fp32.onnx (DFL)
- 建立 registry.yaml, README.md, PROGRESS.md
- 测速脚本 bench_pt.py / bench_rknn.py
- SSH 免密配置完成

### 2026-07-01
- 首次成功导出 9 路 ONNX (解决 conv1x1 注入问题)
- 首次成功导出官方 DFL 版 ONNX
- ONNX Runtime 推理验证通过
