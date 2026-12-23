import React, { useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  Cpu,
  FileImage,
  FileVideo,
  Flame,
  Gauge,
  Image as ImageIcon,
  Layers3,
  Play,
  RotateCcw,
  ShieldCheck,
  UploadCloud,
  Zap,
} from 'lucide-react';
import './styles.css';

const MODELS = {
  yolov8n: { name: 'YOLOv8n', detail: 'Lightweight baseline', params: '3.14M', gflops: '8.76', fps: '91.87' },
  yolo26m: { name: 'YOLO26m', detail: 'High accuracy variant', params: '21.79M', gflops: '75.02', fps: '53.97' },
};

function App() {
  const [model, setModel] = useState('yolov8n');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [outputUrl, setOutputUrl] = useState('');
  const [kind, setKind] = useState('');
  const [detections, setDetections] = useState([]);
  const [counts, setCounts] = useState(null);
  const [status, setStatus] = useState('Ready');
  const [busy, setBusy] = useState(false);
  const [runStats, setRunStats] = useState(null);
  const [liveUrl, setLiveUrl] = useState('');
  const [liveFrame, setLiveFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  const acceptFile = (nextFile) => {
    if (!nextFile) return;
    setFile(nextFile);
    setOutputUrl('');
    setDetections([]);
    setCounts(null);
    setRunStats(null);
    setLiveUrl('');
    setLiveFrame(0);
    setTotalFrames(0);
    setStatus('Source loaded');
    setKind(nextFile.type.startsWith('video/') ? 'video' : 'image');
    setPreview(URL.createObjectURL(nextFile));
  };

  const reset = () => {
    setFile(null);
    setPreview('');
    setOutputUrl('');
    setKind('');
    setDetections([]);
    setCounts(null);
    setRunStats(null);
    setLiveUrl('');
    setLiveFrame(0);
    setTotalFrames(0);
    setStatus('Ready');
    if (inputRef.current) inputRef.current.value = '';
  };

  const runInference = async () => {
    if (!file) return;
    setBusy(true);
    setStatus('Running inference');
    setOutputUrl('');
    setDetections([]);
    if (kind === 'image') {
      setLiveUrl('');
      setLiveFrame(0);
      setTotalFrames(0);
    }

    const form = new FormData();
    form.append('model', model);
    form.append('file', file);

    try {
      if (kind === 'video') {
        const startResponse = await fetch('/api/predict-video', { method: 'POST', body: form });
        const startData = await startResponse.json();
        if (!startResponse.ok) throw new Error(startData.error || 'Unable to start video processing');

        while (true) {
          const jobResponse = await fetch(`/api/job/${startData.jobId}`);
          const job = await jobResponse.json();
          if (!jobResponse.ok) throw new Error(job.error || 'Video job failed');

          setLiveFrame(job.processed || 0);
          setTotalFrames(job.total || 0);
          setDetections(job.detections || []);
          setCounts(job.counts || null);
          if (job.liveUrl) setLiveUrl(`${job.liveUrl}?v=${job.processed || 0}`);

          if (job.status === 'complete') {
            setOutputUrl(job.outputUrl);
            setRunStats({ elapsed: job.elapsed, frames: job.processed, throughput: job.throughput });
            setStatus('Inference complete');
            break;
          }
          if (job.status === 'error') throw new Error(job.error || 'Video inference failed');
          await new Promise((resolve) => setTimeout(resolve, 220));
        }
      } else {
      const response = await fetch('/api/predict', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Inference failed');
      setOutputUrl(data.outputUrl);
      setKind(data.kind);
      setDetections(data.detections || []);
      setCounts(data.counts || null);
      setRunStats({
        elapsed: data.elapsed,
        frames: data.frames,
        throughput: data.throughput,
      });
      setStatus('Inference complete');
      }
    } catch (error) {
      setStatus(error.message);
    } finally {
      setBusy(false);
    }
  };

  const shownDetections = kind === 'image'
    ? detections
    : counts
      ? [{ class: 'fire', confidence: counts.fire }, { class: 'smoke', confidence: counts.smoke }, { class: 'spark', confidence: counts.spark }]
      : [];

  const modelInfo = MODELS[model];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><ShieldCheck size={20} /></div>
          <div>
            <strong>IntelliSafe</strong>
            <span>Detection Console</span>
          </div>
        </div>

        <div className="side-section">
          <span className="section-label">Model</span>
          <div className="model-list">
            {Object.entries(MODELS).map(([id, item]) => (
              <button
                className={`model-option ${model === id ? 'active' : ''}`}
                key={id}
                onClick={() => setModel(id)}
                disabled={busy}
              >
                <span className="radio"><span /></span>
                <span className="model-copy">
                  <strong>{item.name}</strong>
                  <small>{item.detail}</small>
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="side-section specs">
          <span className="section-label">Selected model</span>
          <div className="spec-row"><span>Parameters</span><strong>{modelInfo.params}</strong></div>
          <div className="spec-row"><span>GFLOPs</span><strong>{modelInfo.gflops}</strong></div>
          <div className="spec-row"><span>Video FPS</span><strong>{modelInfo.fps}</strong></div>
        </div>

        <div className="local-status">
          <span className="status-dot" />
          <div><strong>Local runtime</strong><small>Flask + YOLO</small></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div>
            <span className="eyebrow">CSC 354 / IntelliSafe</span>
            <h1>Hazard Detection</h1>
          </div>
          <div className="run-state"><span className={busy ? 'pulse' : ''} />{status}</div>
        </header>

        <div className="workspace">
          <section className="source-panel">
            <div className="panel-heading">
              <div>
                <span className="section-label">Source</span>
                <h2>{file ? file.name : 'No media selected'}</h2>
              </div>
              {file && (
                <button className="icon-button" onClick={reset} title="Clear source" aria-label="Clear source">
                  <RotateCcw size={17} />
                </button>
              )}
            </div>

            {!file ? (
              <button
                className={`dropzone ${dragging ? 'dragging' : ''}`}
                onClick={() => inputRef.current?.click()}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files[0]); }}
              >
                <span className="upload-icon"><UploadCloud size={25} /></span>
                <strong>Upload image or video</strong>
                <small>JPG, PNG, MP4 or MOV</small>
              </button>
            ) : (
              <div className="media-stage">
                {kind === 'video' ? (
                  busy && liveUrl
                    ? <img src={liveUrl} alt="Live annotated video frame" />
                    : outputUrl
                      ? <video src={outputUrl} controls autoPlay muted />
                      : <video src={preview} controls muted />
                ) : outputUrl ? (
                  <img src={outputUrl} alt="Annotated inference result" />
                ) : (
                  <img src={preview} alt="Uploaded source preview" />
                )}
                {busy && kind === 'video' && <div className="live-progress"><strong>{liveFrame}{totalFrames ? ` / ${totalFrames}` : ''}</strong><span>frames processed</span></div>}
              </div>
            )}

            <input
              ref={inputRef}
              className="file-input"
              type="file"
              accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/webm"
              onChange={(event) => acceptFile(event.target.files[0])}
            />

            <button className="run-button" onClick={runInference} disabled={!file || busy}>
              {busy ? <Activity size={18} /> : <Play size={18} fill="currentColor" />}
              {busy ? 'Processing' : 'Run detection'}
            </button>
          </section>

          <aside className="results-panel">
            <div className="panel-heading">
              <div>
                <span className="section-label">Results</span>
                <h2>{detections.length || counts ? 'Detection summary' : 'Awaiting run'}</h2>
              </div>
              {runStats && <span className="elapsed">{runStats.elapsed}s</span>}
            </div>

            <div className="count-grid">
              {['fire', 'smoke', 'spark'].map((name) => {
                const value = kind === 'video' && counts
                  ? counts[name]
                  : detections.filter((det) => det.class === name).length;
                return (
                  <div className="count-card" key={name}>
                    <span className={`hazard-icon ${name}`}>
                      {name === 'fire' ? <Flame size={15} /> : name === 'smoke' ? <Layers3 size={15} /> : <Zap size={15} />}
                    </span>
                    <div><strong>{value || 0}</strong><span>{name}</span></div>
                  </div>
                );
              })}
            </div>

            <div className="detection-list">
              <div className="list-heading"><span>Detected objects</span><span>Confidence</span></div>
              {kind === 'image' && detections.length === 0 && (
                <div className="empty-state"><ImageIcon size={20} /><span>No detections yet</span></div>
              )}
              {kind === 'image' && detections.map((det, index) => (
                <div className="detection-row" key={`${det.class}-${index}`}>
                  <span className={`class-dot ${det.class}`} />
                  <strong>{det.class}</strong>
                  <div className="confidence-track"><span style={{ width: `${det.confidence * 100}%` }} /></div>
                  <span>{Math.round(det.confidence * 100)}%</span>
                </div>
              ))}
              {kind === 'video' && counts && (
                <div className="empty-state video-summary">
                  <FileVideo size={20} />
                  <span>{runStats?.frames || 0} frames processed</span>
                  <small>{runStats?.throughput || 0} FPS local throughput</small>
                </div>
              )}
            </div>

            {runStats && (
              <div className="run-metrics">
                <div><Gauge size={16} /><span><small>Runtime</small><strong>{runStats.elapsed}s</strong></span></div>
                <div><Cpu size={16} /><span><small>Mode</small><strong>{modelInfo.name}</strong></span></div>
              </div>
            )}
          </aside>
        </div>
      </main>
    </div>
  );
}

const rootElement = document.getElementById('root');
const root = globalThis.__INTELLISAFE_ROOT__ || createRoot(rootElement);
globalThis.__INTELLISAFE_ROOT__ = root;
root.render(<App />);
