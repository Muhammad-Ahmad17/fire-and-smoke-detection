# Fire, Smoke, and Spark Detection

Collaborative machine learning and systems integration project for detecting **fire**, **smoke**, and **spark** hazards in images and video using **Ultralytics YOLO26m**.

> **Model & ML Pipeline Attribution:** The core machine learning pipeline, dataset curation, custom `GaussianBlurTrainer` training workflow, trained weights (`model/model/best.pt`), and baseline evaluation outputs under `model/` were built by **[@Uzair047C](https://github.com/Uzair047C)** in **[Uzair047C/fyp](https://github.com/Uzair047C/fyp)** (imported here from upstream commit `5edec4a`).

---

## Credits & Contributors

| Contributor | GitHub | Primary Responsibilities |
| :--- | :--- | :--- |
| **Uzair** | [@Uzair047C](https://github.com/Uzair047C) | Dataset extraction & integrity checks, `YOLO26m` training (`GaussianBlurTrainer`), model weights (`best.pt`), 8-to-3 class merge NMS evaluation & inference outputs ([source repo](https://github.com/Uzair047C/fyp)) |
| **Muhammad Ahmad** | [@Muhammad-Ahmad17](https://github.com/Muhammad-Ahmad17) | Repository integration, evaluation documentation, project reporting, presentation & system/IoT-side interfacing |

**Dataset License & Source:** [Fire-Smoke-Spark (v1, YOLO26 format)](https://universe.roboflow.com/uzairs-workspace-sg232/fire-smoke-spark-jb5ug-ij10k/dataset/1) via Roboflow (`CC BY 4.0`, `6,334` images).

---

## Repository Structure

```text
fire-and-smoke-detection/
├── README.md
└── model/                                  # Imported from Uzair047C/fyp
    ├── model/
    │   └── best.pt                         # Trained YOLO26m weights (~44 MB)
    ├── dataset/fire-smoke/Fire-Smoke-Spark.v1i.yolo26/
    │   ├── data.yaml                       # 8 raw classes, train/valid/test paths
    │   ├── train/                          # 5,503 images + labels
    │   ├── valid/                          # 581 images + labels
    │   └── test/                           # 250 images + labels + test.mp4
    └── training/
        ├── data_uploading.ipynb            # Colab GPU & dataset extraction setup
        ├── integrity_check.ipynb           # Image/label pair validation
        ├── testing_data_format.ipynb       # Sample class visualization
        ├── training.ipynb                  # YOLO26m training with RandomGaussianBlur
        ├── testing.ipynb                   # 3-class merge NMS evaluation & video inference
        └── Outputs/fire-smoke/
            ├── metrics.json                # Full valid & test metrics
            ├── metrics.csv                 # Tabular summary metrics
            └── inference_outputs/          # Annotated valid/test images & test.mp4
```

---

## Model & Evaluation Summary

* **Architecture:** `YOLO26m` (`280` layers unfused, `21,785,224` parameters, `75.0 GFLOPs`; `130` layers fused, `20,355,620` parameters, `68.1 GFLOPs`)
* **Training Setup:** `56` epochs on Google Colab Tesla T4 (`3.265` hours), `imgsz=640`, `batch=22`, `cos_lr=True`, `mosaic=1.0`, `mixup=0.1`, custom `RandomGaussianBlur(p=0.1)` (`training.ipynb`)
* **Post-Processing (`testing.ipynb`):** Consolidates `8` raw dataset classes (`['6', 'Fire', 'Fire-Smoke', 'Smoke', 'fire', 'smoke', 'spark', 'sparks']`) into `3` operational classes (`fire`, `smoke`, `spark`), applying per-class confidence thresholds (`fire: 0.50`, `smoke: 0.50`, `spark: 0.35`) and `batched_nms` (`IoU = 0.60`).

### 3-Class Merged Evaluation (`model/training/Outputs/fire-smoke/metrics.json`)

| Split | Images | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Valid** | 581 | 0.8624 | 0.6684 | 0.7531 | 0.6506 | 0.3526 |
| **Test** | 250 | 0.8649 | 0.6601 | 0.7488 | 0.6670 | 0.3833 |

#### Per-Class Test Breakdown (250 images, IoU 0.5)

| Class | GT Boxes | Predicted | TP | FP | FN | Precision | Recall | F1 | AP@50 | AP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fire` | 218 | 157 | 133 | 24 | 85 | 0.8471 | 0.6101 | 0.7093 | 0.5880 | 0.3348 |
| `smoke` | 213 | 169 | 148 | 21 | 65 | 0.8757 | 0.6948 | 0.7749 | 0.6530 | 0.4045 |
| `spark` | 25 | 22 | 20 | 2 | 5 | 0.9091 | 0.8000 | 0.8511 | 0.7600 | 0.4106 |

---

## Syncing Upstream Model Updates

If upstream updates are pushed to [`Uzair047C/fyp`](https://github.com/Uzair047C/fyp), add the upstream remote once and pull squashed updates into `model/`:

```bash
git remote add uzair-fyp https://github.com/Uzair047C/fyp.git
git subtree pull --prefix=model uzair-fyp main --squash
```
