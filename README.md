# Fire, Smoke, and Spark Detection (`YOLO26m` vs. `YOLOv8n`)

Collaborative machine learning project (CSC 354, Fall 2026, COMSATS University Islamabad, Lahore Campus) comparing two object-detection architectures, **`YOLO26m`** and **`YOLOv8n`**, for detecting **fire**, **smoke**, and **spark** hazards in images and video.

> **Model Attribution:** The **`YOLO26m`** pipeline, dataset preparation, custom `GaussianBlurTrainer` training workflow, trained checkpoint (`yolo26m/yolo26m_outputs/train/weights/best.pt`), and baseline 3-class evaluation under `yolo26m/` were created by **[@Uzair047C](https://github.com/Uzair047C)** (`FA23-BCE-098`) in **[Uzair047C/fyp](https://github.com/Uzair047C/fyp)** (consolidated into `yolo26m/yolo26m_training.ipynb` while preserving all original training/evaluation outputs).

---

## Credits & Contributors

| Contributor | GitHub | Registration | Primary Responsibilities |
| :--- | :--- | :---: | :--- |
| **Muhammad Uzair** | [@Uzair047C](https://github.com/Uzair047C) | `FA23-BCE-098` | `YOLO26m` architecture & training (`GaussianBlurTrainer`), dataset curation & integrity checks, 8-to-3 class merge NMS evaluation ([source repo](https://github.com/Uzair047C/fyp)) |
| **Muhammad Ahmad** | [@Muhammad-Ahmad17](https://github.com/Muhammad-Ahmad17) | `FA23-BCE-113` | `YOLOv8n` baseline training & benchmarking, accuracy–complexity & FPS comparison, repository organization, CEP report & presentation documentation |

**Dataset License & Source:** [Fire-Smoke-Spark (v1, YOLO26 format)](https://universe.roboflow.com/uzairs-workspace-sg232/fire-smoke-spark-jb5ug-ij10k/dataset/1) via Roboflow (`CC BY 4.0`, `6,334` images: `5,503` train / `581` valid / `250` test + `test.mp4`).

---

## Repository Structure

```text
fire-and-smoke-detection/
├── README.md
├── requirements.txt
├── dataset/
│   └── Fire-Smoke-Spark.v1i.yolo26/        # Shared train/valid/test dataset + data.yaml + test.mp4
├── docs/
│   ├── CEP Statement.pdf                   # Course CEP rubric & requirements (CSC 354)
│   ├── proposal.pdf                        # Approved CEP proposal
│   ├── CEP_Report Template.docx            # Formal CEP report template
│   └── CEP_Presentation Template.docx      # CEP presentation template
├── yolo26m/
│   ├── yolo26m_training.ipynb              # Unified YOLO26m data/training/eval/video notebook
│   └── yolo26m_outputs/
│       ├── train/                          # weights/best.pt (~42 MB) + 56-epoch results.csv
│       ├── yolo26m_metrics.json / .csv     # Merged 3-class valid & test metrics
│       ├── yolo26m_training_curves.png     # Loss & validation metric trajectories
│       ├── yolo26m_test_eval/              # Official 8-class test confusion matrix & PR curves
│       ├── yolo26m_test.mp4                # Annotated demo video
│       └── inference_outputs/              # Annotated valid (581) & test (250) images
└── yolov8n/
    ├── yolov8n_training.ipynb              # Unified YOLOv8n training/eval/comparison/FPS notebook
    └── yolov8n_outputs/
        ├── train/                          # weights/{best.pt, last.pt} (~6.2 MB) + results.csv & plots
        ├── yolov8n_metrics.json / .csv     # Merged 3-class valid & test metrics
        ├── yolov8n_training_curves.png     # Train vs. val loss & metric trajectories
        ├── yolov8n_3class_test_cm.png      # 4x4 merged 3-class test confusion matrix
        ├── yolov8n_test_eval/              # Official 8-class test confusion matrix & PR curves
        ├── yolov8n_test.mp4                # Annotated demo video
        └── comparison_summary.json         # Side-by-side YOLOv8n vs. YOLO26m benchmark metrics
```

---

## Model Comparison (`YOLOv8n` vs. `YOLO26m`)

Both models were trained for `56` epochs (`imgsz=640`, `cos_lr=True`, `close_mosaic=15`, `seed=42`) on the identical `Fire-Smoke-Spark` dataset and evaluated using identical 8-to-3 class consolidation (`fire`, `smoke`, `spark`), per-class confidence thresholds (`fire: 0.50`, `smoke: 0.50`, `spark: 0.35`), and `batched_nms` (`IoU = 0.60`).

### 1. Accuracy vs. Computational Complexity (`test` Split, `250` Images, Tesla T4 GPU)

| Metric | `YOLOv8n` (Baseline) | `YOLO26m` (Heavyweight + GaussianBlur) |
| :--- | :---: | :---: |
| **Checkpoint Size (`best.pt`)** | `6.19 MB` | `42.0 MB` |
| **Parameters** | `3,139,704` | `21,785,224` |
| **Computational Cost** | `8.76 GFLOPs` | `75.02 GFLOPs` |
| **Raw 8-Class Test `mAP@50` / `mAP@50-95`** | `0.6545` / `0.4005` | `0.7295` / `0.4550` |
| **Merged 3-Class Test Precision / Recall** | `0.8717` / `0.5811` | `0.8649` / `0.6601` |
| **Merged 3-Class Test F1** | `0.6974` | `0.7488` |
| **Merged 3-Class Test `mAP@50` / `mAP@50-95`** | `0.5810` / `0.3484` | `0.6670` / `0.3833` |
| **T4 Image Validation Throughput** | `6.52 ms/img` (`153.28 FPS`) | `24.31 ms/img` (`41.14 FPS`) |
| **T4 Video Inference (`test.mp4`, `1,358` frames)** | **`91.87 FPS`** (`14.78 s`) | **`53.97 FPS`** (`25.16 s`) |

### 2. Per-Class Merged Test Breakdown (`IoU = 0.50`)

| Model | Class | GT Boxes | Predicted | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8n` | `fire` | 218 | 136 | 118 | 18 | 100 | 0.8676 | 0.5413 | 0.6667 | 0.5095 |
| `YOLOv8n` | `smoke` | 213 | 148 | 130 | 18 | 83 | 0.8784 | 0.6103 | 0.7202 | 0.5713 |
| `YOLOv8n` | `spark` | 25 | 20 | 17 | 3 | 8 | 0.8500 | 0.6800 | 0.7556 | 0.6622 |
| `YOLO26m` | `fire` | 218 | 157 | 133 | 24 | 85 | 0.8471 | 0.6101 | 0.7093 | 0.5880 |
| `YOLO26m` | `smoke` | 213 | 169 | 148 | 21 | 65 | 0.8757 | 0.6948 | 0.7749 | 0.6530 |
| `YOLO26m` | `spark` | 25 | 22 | 20 | 2 | 5 | 0.9091 | 0.8000 | 0.8511 | 0.7600 |
