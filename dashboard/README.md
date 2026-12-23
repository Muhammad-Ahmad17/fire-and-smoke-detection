# IntelliSafe Detection Dashboard

Local React dashboard for YOLOv8n and YOLO26m fire, smoke, and spark inference.

## Run

```bash
cd dashboard
npm install
npm run dev

# in another terminal
python3 app.py
```

Open `http://127.0.0.1:5173`. The Flask API runs on `127.0.0.1:5000`. Uploads and generated outputs remain inside `dashboard/uploads/` and `dashboard/outputs/`.
