"""PT 模型推理 → COCO JSON → pycocotools 评估 (sigma=0.05, 与 RK3588 一致)"""
import sys, json, os, cv2
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

VALID_IMG = config.DATA_YAML.parent / "valid/images"
VALID_LBL = config.DATA_YAML.parent / "valid/labels"

def main():
    model = YOLO(str(config.PT_MODEL))
    img_files = sorted([f for f in os.listdir(VALID_IMG) if f.endswith(('.jpg','.jpeg','.png'))])

    predictions = []
    for img_id, fname in enumerate(img_files):
        img = cv2.imread(str(VALID_IMG / fname))
        if img is None: continue
        results = model(str(VALID_IMG / fname), verbose=False)[0]
        if results.keypoints is None: continue
        kps = results.keypoints.data.cpu().numpy()
        for i in range(len(kps)):
            kpt_flat = []
            for k in range(kps.shape[1]):
                kpt_flat.extend([float(kps[i,k,0]), float(kps[i,k,1]), int(kps[i,k,2])])
            predictions.append({"image_id": img_id, "category_id": 1, "keypoints": kpt_flat,
                              "score": float(results.boxes.conf[i])})

    # GT
    gt_imgs, gt_anns, ann_id = [], [], 0
    for img_id, fname in enumerate(img_files):
        img = cv2.imread(str(VALID_IMG / fname))
        if img is None: continue
        h, w = img.shape[:2]
        gt_imgs.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        lbl = VALID_LBL / (Path(fname).stem + ".txt")
        if not lbl.exists(): continue
        for line in open(lbl):
            p = [float(x) for x in line.strip().split()]
            if len(p) < 5+57: continue
            x, y = (p[1]-p[3]/2)*w, (p[2]-p[4]/2)*h
            abs_w, abs_h = p[3]*w, p[4]*h
            kpt = []; [kpt.extend([p[5+k*3]*w, p[5+k*3+1]*h, int(p[5+k*3+2])]) for k in range(19)]
            gt_anns.append({"id": ann_id, "image_id": img_id, "category_id": 1,
                          "bbox": [x,y,abs_w,abs_h], "area": abs_w*abs_h, "iscrowd": 0,
                          "keypoints": kpt, "num_keypoints": 19}); ann_id += 1

    gt = {"images": gt_imgs, "annotations": gt_anns,
          "categories": [{"id":1,"name":"goat","keypoints":[f"k{i}" for i in range(19)],"skeleton":[]}]}

    with open(config.DATA / "pred.json", "w") as f: json.dump(predictions, f)
    with open(config.DATA / "gt.json", "w") as f: json.dump(gt, f)

    coco_gt = COCO(str(config.DATA / "gt.json"))
    coco_dt = coco_gt.loadRes(str(config.DATA / "pred.json"))
    e = COCOeval(coco_gt, coco_dt, "keypoints")
    e.params.kpt_oks_sigmas = np.array(config.OKS_SIGMAS)
    e.evaluate(); e.accumulate(); e.summarize()

    print(f"\nPT FP32: mAP = {e.stats[0]:.4f}")
    print(f"Results -> {config.RESULTS / 'pt_fp32.txt'}")
    print(f'mAP 0.50      = {stats[1]:.4f}')
    print(f'mAP 0.75      = {stats[2]:.4f}')
    print(f'AR  0.50:0.95 = {stats[5]:.4f}')
    print(f'==========================================')

if __name__ == '__main__':
    main()
