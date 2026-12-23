from pathlib import Path
import os
import shutil
import tempfile
import threading
import time
import uuid

import cv2
import torch
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="dist", static_url_path="")
CORS(app)

MODELS = {
    "yolov8n": {
        "label": "YOLOv8n",
        "path": PROJECT_ROOT / "yolov8n/yolov8n_outputs/train/weights/best.pt",
        "params": "3.14M",
        "gflops": "8.76",
        "fps": "91.87",
    },
    "yolo26m": {
        "label": "YOLO26m",
        "path": PROJECT_ROOT / "yolo26m/yolo26m_outputs/train/weights/best.pt",
        "params": "21.79M",
        "gflops": "75.02",
        "fps": "53.97",
    },
}

FINAL_CLASSES = ("fire", "smoke", "spark")
CONF = {"fire": 0.50, "smoke": 0.50, "spark": 0.35}
MERGE_NMS_IOU = 0.60
SOURCE_TO_FINAL = {
    "Fire": ("fire",), "fire": ("fire",),
    "Smoke": ("smoke",), "smoke": ("smoke",),
    "Fire-Smoke": ("fire", "smoke"),
    "spark": ("spark",), "sparks": ("spark",),
    "6": ("spark",),
}
COLORS = {"fire": (48, 70, 232), "smoke": (225, 145, 51), "spark": (31, 177, 139)}
_loaded = {}
_jobs = {}
_jobs_lock = threading.Lock()


def public_model(model_id):
    return {key: value for key, value in MODELS[model_id].items() if key != "path"}


def get_model(model_id):
    if model_id not in MODELS:
        raise ValueError("Unknown model")
    if model_id not in _loaded:
        weight_path = MODELS[model_id]["path"]
        if not weight_path.is_file():
            raise FileNotFoundError(str(weight_path))
        model = YOLO(str(weight_path))
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        class_map = {int(index): SOURCE_TO_FINAL[str(name)] for index, name in names.items()}
        _loaded[model_id] = (model, class_map)
    return _loaded[model_id]


def merge_detections(result, class_map):
    boxes, scores, labels = [], [], []
    if result.boxes is None:
        return []
    for box, score, cid in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
        result.boxes.cls.int().cpu().tolist(),
    ):
        cid = int(cid)
        for name in class_map[cid]:
            if score >= CONF[name]:
                boxes.append(box)
                scores.append(score)
                labels.append(FINAL_CLASSES.index(name))

    if not boxes:
        return []

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        from torchvision.ops import batched_nms
        keep = batched_nms(
            torch.tensor(boxes, device=device),
            torch.tensor(scores, device=device),
            torch.tensor(labels, device=device),
            MERGE_NMS_IOU,
        ).cpu().tolist()
    except Exception:
        keep = range(len(boxes))

    detections = []
    for index in keep:
        detections.append({
            "class": FINAL_CLASSES[labels[index]],
            "confidence": round(scores[index], 4),
            "box": [round(value, 1) for value in boxes[index]],
        })
    return detections


def draw_detections(frame, detections):
    for det in detections:
        name = det["class"]
        x1, y1, x2, y2 = map(int, det["box"])
        color = COLORS[name]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f'{name} {det["confidence"]:.2f}'
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - 24)), (x1 + width + 8, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def process_video_job(job_id, model_id, input_path, suffix):
    started = time.perf_counter()
    try:
        model, class_map = get_model(model_id)
        capture = cv2.VideoCapture(str(input_path))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        output_name = f"{job_id}_annotated.mp4"
        output_path = OUTPUT_DIR / output_name
        live_name = f"{job_id}_live.jpg"
        live_path = OUTPUT_DIR / live_name
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        all_detections = []
        processed = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(source=frame, conf=min(CONF.values()), iou=0.99, verbose=False)[0]
            detections = merge_detections(result, class_map)
            all_detections.extend(detections)
            annotated = draw_detections(frame, detections)
            writer.write(annotated)
            processed += 1

            if processed == 1 or processed % 3 == 0 or processed == total:
                live_tmp = live_path.with_name(live_path.stem + '.tmp.jpg')
                cv2.imwrite(str(live_tmp), annotated)
                os.replace(live_tmp, live_path)
                counts = {name: sum(1 for det in all_detections if det["class"] == name) for name in FINAL_CLASSES}
                with _jobs_lock:
                    _jobs[job_id].update({
                        "status": "processing",
                        "processed": processed,
                        "total": total,
                        "liveUrl": f"/outputs/{live_name}",
                        "detections": detections,
                        "counts": counts,
                    })

        capture.release()
        writer.release()
        elapsed = time.perf_counter() - started
        counts = {name: sum(1 for det in all_detections if det["class"] == name) for name in FINAL_CLASSES}
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "complete",
                "processed": processed,
                "total": total,
                "liveUrl": f"/outputs/{live_name}",
                "outputUrl": f"/outputs/{output_name}",
                "detections": all_detections[-100:],
                "counts": counts,
                "elapsed": round(elapsed, 3),
                "throughput": round(processed / elapsed, 2),
                "model": public_model(model_id),
            })
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id].update({"status": "error", "error": str(exc)})
    finally:
        input_path.unlink(missing_ok=True)


@app.get("/api/models")
def model_status():
    return jsonify({"models": {key: public_model(key) for key in MODELS}, "device": "CUDA" if torch.cuda.is_available() else "CPU"})


@app.post("/api/predict")
def predict():
    model_id = request.form.get("model", "yolov8n")
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    try:
        model, class_map = get_model(model_id)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    suffix = Path(file.filename).suffix.lower()
    run_id = uuid.uuid4().hex[:10]
    input_path = UPLOAD_DIR / f"{run_id}{suffix}"
    file.save(input_path)

    started = time.perf_counter()
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

    try:
        if suffix in image_exts:
            frame = cv2.imread(str(input_path))
            if frame is None:
                raise ValueError("Unable to decode image")
            result = model.predict(source=frame, conf=min(CONF.values()), iou=0.99, verbose=False)[0]
            detections = merge_detections(result, class_map)
            annotated = draw_detections(frame, detections)
            output_name = f"{run_id}_annotated.jpg"
            cv2.imwrite(str(OUTPUT_DIR / output_name), annotated)
            elapsed = time.perf_counter() - started
            return jsonify({
                "kind": "image",
                "outputUrl": f"/outputs/{output_name}",
                "detections": detections,
                "elapsed": round(elapsed, 3),
                "model": public_model(model_id),
            })

        if suffix in video_exts:
            capture = cv2.VideoCapture(str(input_path))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            output_name = f"{run_id}_annotated.mp4"
            output_path = OUTPUT_DIR / output_name
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            all_detections = []
            processed = 0

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.predict(source=frame, conf=min(CONF.values()), iou=0.99, verbose=False)[0]
                detections = merge_detections(result, class_map)
                all_detections.extend(detections)
                writer.write(draw_detections(frame, detections))
                processed += 1

            capture.release()
            writer.release()
            elapsed = time.perf_counter() - started
            counts = {name: sum(1 for det in all_detections if det["class"] == name) for name in FINAL_CLASSES}
            return jsonify({
                "kind": "video",
                "outputUrl": f"/outputs/{output_name}",
                "detections": all_detections[-100:],
                "counts": counts,
                "frames": processed,
                "totalFrames": total,
                "elapsed": round(elapsed, 3),
                "throughput": round(processed / elapsed, 2),
                "model": public_model(model_id),
            })

        return jsonify({"error": "Unsupported file type"}), 400
    finally:
        input_path.unlink(missing_ok=True)


@app.post("/api/predict-video")
def predict_video_async():
    model_id = request.form.get("model", "yolov8n")
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400
    if model_id not in MODELS:
        return jsonify({"error": "Unknown model"}), 400

    suffix = Path(file.filename).suffix.lower()
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    if suffix not in video_exts:
        return jsonify({"error": "Unsupported video type"}), 400

    job_id = uuid.uuid4().hex[:10]
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"
    file.save(input_path)
    with _jobs_lock:
        _jobs[job_id] = {"status": "queued", "processed": 0, "total": 0}
    thread = threading.Thread(target=process_video_job, args=(job_id, model_id, input_path, suffix), daemon=True)
    thread.start()
    return jsonify({"jobId": job_id, "kind": "video"})


@app.get("/api/job/<job_id>")
def job_status(job_id):
    with _jobs_lock:
        job = dict(_jobs.get(job_id, {}))
    if not job:
        return jsonify({"error": "Unknown job"}), 404
    return jsonify(job)


@app.get("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.get("/<path:path>")
def frontend(path):
    candidate = app.static_folder / path
    if candidate.is_file():
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)
