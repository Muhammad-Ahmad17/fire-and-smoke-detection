# Viva & Technical Defense Guide: Fire, Smoke, and Spark Detection (`YOLOv8n` vs. `YOLO26m`)

This guide explains every machine learning concept, code parameter, metric, and design choice in your project using simple **What / Why / How / What Factors Affect It / What If** breakdowns so you can confidently defend your work in the Viva.

---

## Part 1: Core ML & Computer Vision Terminologies

### 1. Object Detection vs. Image Classification
* **What it is:** Image classification assigns one label to an entire image (e.g., "this photo has fire"). **Object detection** predicts **where** each object is (`[x1, y1, x2, y2]` bounding box), **what** it is (`fire`, `smoke`, or `spark`), and **how confident** the model is (`0.0` to `1.0`).
* **Why we need it:** In a factory or warehouse CCTV frame, you need to know whether a spark or flame is near electrical switchgear vs. harmless background lighting, and multiple hazards (`fire` + `smoke`) can appear in the same frame simultaneously.

### 2. Single-Stage (YOLO) vs. Two-Stage Detectors (Faster R-CNN)
* **What it is:**
  * *Two-stage detectors* (e.g., Faster R-CNN) first propose candidate regions and then classify each region in a second pass (high accuracy, slower speed).
  * *Single-stage detectors* (**YOLO: You Only Look Once**) predict bounding boxes and class probabilities across the whole image in **one single forward pass** through the neural network.
* **Why we use YOLO:** Our proposal requires real-time video monitoring (`>= 15 FPS`), which single-stage YOLO models achieve easily (`91.87 FPS` for `YOLOv8n`, `53.97 FPS` for `YOLO26m` on Tesla T4).

### 3. Model Complexity: Parameters, Layers, and GFLOPs
* **Parameters (`3.14M` vs. `21.79M`):** Learned weights inside the neural network. More parameters give higher capacity to learn subtle visual patterns (like thin smoke or small sparks), but increase memory size (`6.19 MB` vs. `42.0 MB`) and overfitting risk on small datasets.
* **GFLOPs (`8.76` vs. `75.02`):** Giga Floating-Point Operations per forward pass at `640 x 640`. This directly controls **inference speed** and hardware cost. `YOLOv8n` requires **`8.56x` fewer** computations than `YOLO26m`, making it `1.7x` faster on video (`91.87` vs. `53.97 FPS`).
* **Architecture differences:**
  * **`YOLOv8n` (Nano):** Uses `C2f` (Cross-Stage Partial) feature blocks and an anchor-free decoupled head with **Distribution Focal Loss (DFL)**. Initialized from COCO pretrained weights (`yolov8n.pt`, Transfer Learning).
  * **`YOLO26m` (Medium):** Uses `C3k2` blocks, `SPPF` (Spatial Pyramid Pooling Fast), `C2PSA` attention modules, and an `L1` box regression loss alongside CIoU/BCE.

### 4. Training Loss Functions (`box_loss`, `cls_loss`, `dfl_loss` / `l1_loss`)
During training, the model minimizes a weighted sum:

$$L_{\text{total}} = \lambda_{\text{box}} \cdot L_{\text{CIoU}} + \lambda_{\text{cls}} \cdot L_{\text{BCE}} + \lambda_{\text{reg}} \cdot L_{\text{reg}}$$

* **Box Loss (`L_CIoU`, weight `7.5`):** Measures how far the predicted bounding box is from the ground-truth box (overlap, center distance, and aspect ratio). If `box_loss` is high, boxes are poorly aligned.
* **Classification Loss (`L_BCE`, weight `0.5`):** Binary Cross-Entropy measuring whether the predicted class probabilities match the true class (`fire`, `smoke`, `spark`). If `cls_loss` is high, the model confuses classes (e.g., mistaking bright sun/orange lights for fire, or steam/clouds for smoke).
* **Regression Loss (`DFL` in YOLOv8n / `L1` in YOLO26m):** Refines exact box edge coordinates.
* **Factors affecting training vs. validation loss:**
  * *Underfitting:* Both train and val losses stay high (model too small, too few epochs, or learning rate too low).
  * *Overfitting:* Train loss keeps dropping while val loss starts rising (model memorizes training images; prevented via augmentations like Mosaic, MixUp, GaussianBlur, and early stopping `patience=50`).

### 5. IoU (Intersection over Union)
* **What it is:** Overlap ratio between predicted box $A$ and ground-truth box $B$:
  $$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A \cup B)}$$
* **Why `IoU >= 0.50` is used:** A predicted box only counts as a **True Positive (TP)** if it overlaps the real object by at least `50%` (`IoU >= 0.50`). If overlap is `< 0.50`, it is penalized as a **False Positive (FP)**, and the missed ground-truth box becomes a **False Negative (FN)**.
* **What if IoU threshold increases (e.g., `0.75`)?** Localization must be much tighter, so `TP` drops and `FP`/`FN` rise. That is why `mAP@50-95` is always lower than `mAP@50`.

### 6. Precision, Recall, F1-Score, `Accuracy_det`, and mAP
* **Precision (`TP / (TP + FP)`):** *"When the model raises an alarm, how often is it actually a real hazard?"*
  * **High Precision (`0.8717` YOLOv8n, `0.8649` YOLO26m):** Very few false alarms.
  * **What increases Precision:** Raising the confidence threshold (`CONF`), or suppressing duplicate overlapping boxes with NMS.
* **Recall (`TP / (TP + FN)`):** *"Out of all real fires/smoke/sparks present, how many did the model catch?"*
  * **Recall (`0.5811` YOLOv8n, `0.6601` YOLO26m):** `YOLO26m` catches noticeably more real hazards (`FN` drops from `191` to `155` on the 250-image test split).
  * **What increases Recall:** Lowering the confidence threshold (`CONF`), using a higher-capacity model (`YOLO26m`), or adding more diverse training examples.
* **The Precision-Recall Tradeoff:** Raising `CONF` increases Precision (fewer false alarms) but lowers Recall (misses weak/small hazards). Lowering `CONF` increases Recall but risks more false alarms.
* **F1-Score (`2 * P * R / (P + R)`):** Harmonic mean balancing Precision and Recall (`0.6974` YOLOv8n vs. `0.7488` YOLO26m).
* **`Accuracy_det` (`TP / (TP + FP + FN)`):** Also called Critical Success Index (CSI) or Jaccard detection accuracy. **Why not standard `(TP + TN) / Total`?** Because in object detection, background pixels have infinite possible negative boxes, so there is no fixed `TN` count.
* **AP@50 and mAP@50:** Average Precision is the area under the Precision-Recall curve at `IoU = 0.50` for one class; **mAP@50** is the mean across all classes (`0.5810` YOLOv8n vs. `0.6670` YOLO26m merged; `0.6545` vs. `0.7295` raw).
* **mAP@50-95:** Average of mAP computed at 10 IoU thresholds (`0.50, 0.55, ..., 0.95`), rewarding tight box localization (`0.3484` YOLOv8n vs. `0.3833` YOLO26m).

### 7. Confusion Matrix & Precision-Recall (PR) Curve
* **How to read the `4 x 4` Test Confusion Matrix (`yolov8n_3class_test_cm.png`):**
  * **Diagonal cells (`fire->fire: 118`, `smoke->smoke: 129`, `spark->spark: 16`):** Correct detections (`TP`).
  * **Last column (`background` predicted):** Missed real hazards (`FN`: `100` fire, `80` smoke, `4` spark).
  * **Last row (`background` ground truth):** False alarms on background objects (`FP`: `11` fire, `18` smoke, `3` spark).
  * **Off-diagonal hazard cells (e.g., `smoke->fire: 3`):** Class confusions where smoke was labeled fire or vice versa.
* **How to read PR Curves (`BoxPR_curve`):** Higher curves closer to the top-right corner `(Recall=1, Precision=1)` represent better detectors across all confidence thresholds.

---

## Part 2: Training Hyperparameters & Design Choices in Your Code

| Parameter | Value Used | What It Does & Why We Used It | What Happens If Changed |
| :--- | :--- | :--- | :--- |
| **`epochs`** | `56` | Number of full passes over the `5,503` training images. Matched between `YOLOv8n` and `YOLO26m` for fair comparison. | Too few (`10-20`): underfitting. Too many (`200+`): longer runtime and overfitting risk. |
| **`patience`** | `50` | Stops training early if validation mAP does not improve for 50 consecutive epochs. | Lower (`10`): may stop before `close_mosaic` fine-tuning kicks in. |
| **`imgsz`** | `640` | Resizes images to `640 x 640` pixels before feeding into YOLO. Standard balance of small-spark visibility and GPU speed. | Smaller (`320`): faster FPS, but misses small sparks/distant flames. Larger (`1280`): slower FPS and much higher VRAM. |
| **`batch` & `nbs`** | `32` (v8n) / `22` (26m), `nbs=64` | Number of images per gradient step. `YOLOv8n` fits `32` easily on Tesla T4; `YOLO26m` uses `22` (`12.5 GB` VRAM). Ultralytics normalizes effective batch updates via `nbs=64`. | Too large: CUDA Out-of-Memory (OOM). Too small (`2-4`): noisy gradients and slower epochs. |
| **`amp=True`** | `True` (FP16) | Automatic Mixed Precision runs convolutions in 16-bit floats instead of 32-bit, nearly doubling GPU speed and halving VRAM. | `False` (FP32): ~2x slower training and higher VRAM usage with minimal accuracy difference. |
| **`cos_lr=True`** | `True` (`lr0=0.01 -> lrf=0.01`) | Cosine learning rate scheduler smoothly decays learning rate from `0.01` down to `0.0001` (`lr0 * lrf`), helping fine convergence in late epochs. | Constant high LR: loss oscillates and never settles cleanly. |
| **`mosaic=1.0` & `close_mosaic=15`** | `1.0`, last `15` epochs off | Mosaic stitches 4 random training images together so the model learns different object scales and contexts. `close_mosaic=15` turns it off at **epoch 41** (`56 - 15`) so the final 15 epochs fine-tune on real un-cropped images. | Removing `close_mosaic`: final bounding boxes can be slightly less accurate on natural full-frame scenes (you can literally see the loss drop at epoch 41 in Fig. 4.1!). |
| **`mixup=0.1`** | `0.1` | Blends two images and their labels linearly 10% of the time, regularizing against overfitting. | Too high (`0.5+`): blurs edges of small sparks and hurts precision. |
| **`degrees=10.0`, `fliplr=0.5`, `flipud=0.0`** | `+10/-10` deg, 50% horiz, 0% vert | Simulates tilted cameras and left-right mirror views. **`flipud=0.0` (no vertical flip)** because flames and rising smoke follow gravity (upside-down smoke plumes look unnatural). | Enabling `flipud=0.5`: teaches unrealistic upside-down fire/smoke geometry. |
| **`RandomGaussianBlur(p=0.1)`** | `p=0.1`, kernels `3, 5, 7` | Used in partner's `GaussianBlurTrainer` (`YOLO26m`) to make the detector robust to out-of-focus or smoky CCTV lenses. | Too high (`p=0.8`): destroys fine spark texture. |
| **`seed=42`** | `42` | Fixes random number generators so experiments are reproducible. | Different seeds give slightly varied initial batch shuffling. |

---

## Part 3: Post-Processing, Merging & Evaluation Explained

### 1. Why Are There 8 Raw Classes (`data.yaml`) and 3 Output Classes?
* **Raw classes (`data.yaml`):** `['6', 'Fire', 'Fire-Smoke', 'Smoke', 'fire', 'smoke', 'spark', 'sparks']`.
* **Why 8 existed:** The Roboflow dataset merged multiple sub-datasets with inconsistent casing (`Fire` vs. `fire`, `Smoke` vs. `smoke`, `spark` vs. `sparks`), a combined class (`Fire-Smoke`), and an unrenamed numeric class `'6'` representing welding sparks.
* **Why mapping `'6'` -> `'spark'` was crucial:** In `train`, `'6'` contains **`1,950` annotations** while `'spark'` + `'sparks'` only had `172`. Mapping `'6'` to `'spark'` prevented throwing away 92% of spark training examples (`2,122` total training spark boxes).
* **How `'Fire-Smoke'` works:** In `SOURCE_TO_FINAL`, `'Fire-Smoke'` maps to `("fire", "smoke")`, meaning a box labeled `'Fire-Smoke'` emits both a `fire` detection and a `smoke` detection.

### 2. Why `iou=0.99` in `model.predict()` Before `_merge()`?
* **Normally**, YOLO runs NMS *inside* `model.predict()` per raw class ID.
* **The problem:** If a flame triggers both raw class `1` (`'Fire'`) and raw class `4` (`'fire'`) on the same spot, standard raw-class NMS will NOT suppress them because their raw IDs (`1` vs `4`) are different! Conversely, setting `iou=0.99` passes all candidate boxes cleanly into `_merge()`, where `SOURCE_TO_FINAL` maps them first and then `batched_nms` deduplicates them properly.

### 3. Why Confidence Thresholds Are `fire: 0.50`, `smoke: 0.50`, `spark: 0.35`
* **Fire & Smoke (`0.50`):** Large, visually bright/textured objects; `0.50` keeps false positives low (`Precision ~0.85-0.88`).
* **Spark (`0.35`):** Sparks are very small, bright, fast-moving point streaks and rare in `valid` (`71` boxes) and `test` (`25` boxes). Using `0.35` improves `spark` recall (`0.8000` in `YOLO26m`, `0.6800` in `YOLOv8n`) without flooding false alarms (`0.9091` precision in `YOLO26m`).

### 4. How `batched_nms(..., MERGE_NMS_IOU=0.60)` Works
1. Takes all boxes that passed `CONF[name]`, sorted by confidence descending.
2. Keeps the highest-confidence box for a class (e.g., `fire` `0.85`), and removes any other box **of the same final class (`fire`)** whose `IoU > 0.60` with it.
3. Because `batched_nms` is **class-aware**, a `smoke` box overlapping a `fire` box is **kept** (both hazards can overlap!), whereas a duplicate `fire` box from `'Fire'` + `'fire'` is **collapsed** (`1,803` collapsed in `YOLOv8n`, `2,066` in `YOLO26m` on test).

### 5. Why `_load_gt()` Converts Polygons to Bounding Boxes
* `493` out of `8,941` label rows across `train/valid/test` (`360` train, `83` valid, `50` test) were exported as segmentation polygons (`> 5` numbers per row) instead of standard 4-value YOLO boxes.
* `_load_gt()` extracts `[min(xs), min(ys), max(xs), max(ys)]` so every ground-truth annotation evaluates consistently as a bounding box.

### 6. Why Raw `val()` `mAP@50` (`0.7295` / `0.6545`) Differs from Merged 3-Class `mAP@50` (`0.6670` / `0.5810`)
* Official `model.val()` evaluates **all confidence scores down to `0.001`** on the raw 8 classes (giving a higher Precision-Recall area).
* Our merged 3-class evaluation applies **strict deployment confidence gates (`0.50` / `0.50` / `0.35`)**, discarding low-confidence candidates below `0.50` (`fire`/`smoke`) and `0.35` (`spark`), which gives realistic production metrics at the chosen operating point.

---

## Part 4: 20 "How / Why / What If" Viva Questions & Answers

1. **Q: What problem does your project solve and why not just use a smoke detector?**
   * *A:* Point smoke/heat sensors wait for smoke or heat to physically reach ceiling units, which is slow in high-ceiling warehouses or open sites. Vision-based detection via CCTV flags fire, smoke, and sparks instantaneously at a distance.
2. **Q: Why did you compare `YOLOv8n` and `YOLO26m` instead of just running one model?**
   * *A:* The CEP statement requires comparing at least two ML algorithms on error/accuracy and computational complexity (WP 2). `YOLOv8n` represents an edge-friendly nano detector (`8.76 GFLOPs`, `91.87 FPS`), while `YOLO26m` represents a higher-capacity detector (`75.02 GFLOPs`, `53.97 FPS`).
3. **Q: If `YOLOv8n` and `YOLO26m` are both YOLO, how are they different?**
   * *A:* They have different backbones, heads, loss functions, and scales: `YOLOv8n` uses `C2f` blocks and `DFL` (`3.14M` params, `6.19 MB`), while `YOLO26m` uses `C3k2` + `SPPF` + `C2PSA` attention and `L1` regression (`21.79M` params, `42.0 MB`).
4. **Q: Why did `YOLO26m` get higher accuracy (`0.6670` vs. `0.5810` merged `mAP@50`)?**
   * *A:* Nearly `7x` more parameters, `C2PSA` attention layers, and `GaussianBlurTrainer` augmentation help it capture faint smoke and small flames better (`+7.9%` higher recall than `YOLOv8n`).
5. **Q: Why is `YOLOv8n` still valuable if its `mAP@50` is lower?**
   * *A:* It has **`6.94x` fewer parameters**, **`8.56x` fewer GFLOPs**, **`6.79x` smaller file size**, and **`1.7x` faster video FPS** (`91.87` vs. `53.97 FPS`), making it ideal for CPU or low-power edge devices.
6. **Q: What happens if you lower `CONF['fire']` from `0.50` to `0.25`?**
   * *A:* Recall will rise (fewer missed fires, `FN` drops from `100`/`85`), **but** Precision will drop (more false alarms from orange lights, sunsets, or reflections).
7. **Q: What happens if you increase `MERGE_NMS_IOU` from `0.60` to `0.90`?**
   * *A:* Fewer overlapping duplicate boxes are suppressed (`collapsed` count drops), causing multiple boxes on the same flame and hurting Precision (`FP` increases).
8. **Q: What happens if you use class-agnostic NMS instead of `batched_nms`?**
   * *A:* A `fire` box and a `smoke` box in the same region would suppress each other, losing one of the two hazard labels. `batched_nms` keeps different classes independent.
9. **Q: What if you turned `flipud=0.5` ON during training?**
   * *A:* Vertical flipping creates upside-down flames and downward-pouring smoke plumes, which hurts real-world accuracy because real fire/smoke obeys gravity.
10. **Q: Why did you use Transfer Learning (`yolov8n.pt`) instead of training from random weights?**
    * *A:* Pretrained COCO weights already know edges, shapes, and textures, allowing fast convergence in `56` epochs on `5,503` images without overfitting.
11. **Q: How do you know your models did not severely overfit?**
    * *A:* In Fig. 4.1, validation `mAP@50` rises steadily alongside dropping training loss and stays stable after epoch 41, and test set 3-class F1 (`0.6974` YOLOv8n, `0.7488` YOLO26m) closely matches validation F1 (`0.6967`, `0.7531`).
12. **Q: Why did `YOLOv8n` have `0.5884` valid `mAP@50` vs `0.5810` test `mAP@50`, while `YOLO26m` had `0.6506` valid vs `0.6670` test?**
    * *A:* Minor natural variance between `581` validation images and `250` unseen test images; both models generalize consistently without collapsing on the test split.
13. **Q: What does the spike/drop at Epoch 41 in Fig. 4.1 mean?**
    * *A:* `close_mosaic=15` turns off 4-image Mosaic stitching for the last 15 epochs (`56 - 15 = 41`). Without artificial 4-tile borders, training box and classification losses drop cleanly.
14. **Q: Why did `YOLO26m` use `batch=22` while `YOLOv8n` used `batch=32`?**
    * *A:* `YOLO26m` is much larger and needed `12.5 GB` VRAM at `batch=22` on a `15 GB` Tesla T4 GPU, whereas `YOLOv8n` fits `batch=32` easily. Ultralytics normalizes gradient accumulation via `nbs=64`.
15. **Q: Why is `spark` recall higher (`0.800` in `YOLO26m`) than `fire` (`0.610`) on test?**
    * *A:* Two reasons: `spark` uses a lower confidence gate (`0.35` vs `0.50`) and test only has `25` distinct high-contrast industrial spark boxes (`20` detected).
16. **Q: What is the difference between `mAP@50` and `mAP@50-95`?**
    * *A:* `mAP@50` only checks `IoU >= 0.50` (is the box roughly in the right place?), while `mAP@50-95` averages across `0.50, 0.55, ..., 0.95`, penalizing loose box edges (smoke has diffuse boundaries, so `mAP@50-95` is naturally lower).
17. **Q: How is `FPS` measured in your benchmark?**
    * *A:* End-to-end wall-clock throughput on [`test.mp4`](file:///home/muhammad-ahmad/work/fire-and-smoke-detection/dataset/Fire-Smoke-Spark.v1i.yolo26/test/test.mp4) (`1,358` frames) including frame reading, YOLO forward pass, 8-to-3 mapping, and `batched_nms`: `1358 / 14.78s = 91.87 FPS` (`YOLOv8n`) and `1358 / 25.16s = 53.97 FPS` (`YOLO26m`).
18. **Q: What factors affect FPS in real deployment?**
    * *A:* Input resolution (`imgsz`), model GFLOPs (`8.76` vs `75.02`), hardware (GPU vs CPU), precision (`FP16`/`INT8` vs `FP32`), and video decoding/drawing overhead.
19. **Q: Why did `CEP_Report.pdf` report `Accuracy_det = TP / (TP + FP + FN)`?**
    * *A:* Object detection has no fixed `True Negative` box count, so standard classification accuracy `(TP+TN)/Total` is undefined; `TP/(TP+FP+FN)` (Critical Success Index) is the standard detection equivalent.
20. **Q: If you had more time, how would you improve this system?**
    * *A:* Lower `CONF['fire']` slightly (`0.40-0.45`) or tune thresholds via F1 sweep to improve `fire` recall, add temporal persistence (alert only if hazard appears in `N` consecutive frames to eliminate flicker false alarms), and export `YOLOv8n` to ONNX/INT8 for edge deployment.
