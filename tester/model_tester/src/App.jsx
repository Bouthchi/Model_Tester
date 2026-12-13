import { useCallback, useEffect, useRef, useState } from "react";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import * as mobilenet from "@tensorflow-models/mobilenet";
import "@tensorflow/tfjs";
import QRCode from "qrcode";
import styles from "./App.module.css";

const MODES = [
  { id: "coco", label: "COCO-SSD", blurb: "Finds objects and draws boxes (80 types)" },
  { id: "mobilenet", label: "MobileNet", blurb: "Names the whole scene (1,000 categories, no boxes)" },
  { id: "gemini", label: "Gemini", blurb: "Cloud AI describes the scene in words" },
];

const GEMINI_GAP_MS = 4000; // pause between Gemini requests (protects the free quota)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const emptyStats = () => ({ runs: 0, totalMs: 0, loadMs: null, right: 0, wrong: 0 });

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const grabRef = useRef(null);
  const modelsRef = useRef({});
  const loadingRef = useRef({});
  const recentRef = useRef({});

  const [mode, setMode] = useState("coco");
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [modelState, setModelState] = useState({ coco: "idle", mobilenet: "idle", gemini: "ready" });
  const [stats, setStats] = useState({ coco: emptyStats(), mobilenet: emptyStats(), gemini: emptyStats() });
  const [result, setResult] = useState(null);
  const [live, setLive] = useState(null);
  const [showQR, setShowQR] = useState(false);
  const [qrImage, setQrImage] = useState("");
  const [showStats, setShowStats] = useState(false);
  const [copied, setCopied] = useState(false);
  const [saved, setSaved] = useState(false);

  // ---------- camera ----------
  useEffect(() => {
    let stream;
    (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false,
        });
        const v = videoRef.current;
        v.srcObject = stream;
        await v.play().catch(() => {});
        setCameraReady(true);
      } catch {
        setCameraError("The camera is blocked or unavailable. Allow camera access and reload the page.");
      }
    })();
    return () => stream && stream.getTracks().forEach((t) => t.stop());
  }, []);

  // ---------- model loading (the time taken is recorded) ----------
  const loadModel = useCallback((id) => {
    if (id === "gemini") return Promise.resolve(null);
    if (loadingRef.current[id]) return loadingRef.current[id];
    setModelState((s) => ({ ...s, [id]: "loading" }));
    const t0 = performance.now();
    loadingRef.current[id] = (id === "coco" ? cocoSsd.load() : mobilenet.load())
      .then((m) => {
        modelsRef.current[id] = m;
        const ms = Math.round(performance.now() - t0);
        setStats((s) => ({ ...s, [id]: { ...s[id], loadMs: ms } }));
        setModelState((s) => ({ ...s, [id]: "ready" }));
        return m;
      })
      .catch(() => {
        setModelState((s) => ({ ...s, [id]: "error" }));
        delete loadingRef.current[id];
        return null;
      });
    return loadingRef.current[id];
  }, []);

  // load the first model, then quietly fetch the other one so switching is instant
  useEffect(() => {
    loadModel("coco").then(() => loadModel("mobilenet"));
  }, [loadModel]);

  // ---------- helpers ----------
  const record = useCallback((id, ms) => {
    const arr = recentRef.current[id] || (recentRef.current[id] = []);
    arr.push(ms);
    if (arr.length > 20) arr.shift();
    const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
    setLive({ id, ms: avg });
    setStats((s) => ({ ...s, [id]: { ...s[id], runs: s[id].runs + 1, totalMs: s[id].totalMs + ms } }));
  }, []);

  const clearCanvas = () => {
    const c = canvasRef.current;
    if (c) c.getContext("2d").clearRect(0, 0, c.width, c.height);
  };

  const drawBoxes = (items) => {
    const c = canvasRef.current;
    const v = videoRef.current;
    if (!c || !v) return;
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    const font = Math.max(16, Math.round(c.width / 38));
    ctx.lineWidth = Math.max(3, Math.round(c.width / 250));
    ctx.font = `bold ${font}px sans-serif`;
    items.forEach((it) => {
      const [x, y, w, h] = it.bbox;
      ctx.strokeStyle = "#22c55e";
      ctx.strokeRect(x, y, w, h);
      const label = `${it.label} ${Math.round(it.score * 100)}%`;
      const tw = ctx.measureText(label).width + 12;
      ctx.fillStyle = "#22c55e";
      ctx.fillRect(x, Math.max(0, y - font - 8), tw, font + 8);
      ctx.fillStyle = "#000";
      ctx.fillText(label, x + 6, Math.max(font, y - 8));
    });
  };

  const grabFrame = () => {
    const v = videoRef.current;
    const c = grabRef.current;
    if (!v || !c || !v.videoWidth) return null;
    const w = 512;
    c.width = w;
    c.height = Math.round((v.videoHeight / v.videoWidth) * w);
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.6).split(",")[1];
  };

  // ---------- the loop for whichever model is selected ----------
  useEffect(() => {
    if (!cameraReady) return;
    let stopped = false;
    setResult(null);
    clearCanvas();

    const localOnce = async () => {
      const model = await loadModel(mode);
      if (stopped) return;
      if (!model) { await sleep(800); return; }
      const video = videoRef.current;
      const t0 = performance.now();
      let items;
      if (mode === "coco") {
        const preds = await model.detect(video); // library default: scores of 0.5 and above
        items = preds.map((p) => ({ label: p.class, score: p.score, bbox: p.bbox }));
      } else {
        const preds = await model.classify(video, 3);
        items = preds.map((p) => ({ label: p.className.split(",")[0].trim(), score: p.probability }));
      }
      const ms = performance.now() - t0;
      if (stopped) return;
      record(mode, ms);
      setResult({ mode, items });
      if (mode === "coco") drawBoxes(items); else clearCanvas();
    };

    const geminiOnce = async () => {
      const frame = grabFrame();
      if (!frame) { await sleep(500); return; }
      const t0 = performance.now();
      setResult((r) => (r && r.mode === "gemini" ? { ...r, busy: true } : { mode: "gemini", busy: true }));
      let wait = GEMINI_GAP_MS;
      try {
        const res = await fetch("/api/gemini", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: frame }),
        });
        const data = await res.json().catch(() => ({}));
        const ms = performance.now() - t0;
        if (stopped) return;
        if (!res.ok) {
          const quota = res.status === 429;
          wait = quota ? 60000 : 8000;
          setResult({
            mode: "gemini",
            error: quota
              ? "Gemini's free request limit was reached. Pausing for a minute."
              : `Gemini could not answer (${res.status}). ${data.error ? String(data.error).slice(0, 160) : ""}`,
          });
        } else {
          record("gemini", ms);
          setResult({ mode: "gemini", text: data.description, model: data.model });
        }
      } catch {
        if (stopped) return;
        wait = 8000;
        setResult({ mode: "gemini", error: "Could not reach the Gemini function. Check the connection." });
      }
      await sleep(wait);
    };

    (async () => {
      while (!stopped) {
        const v = videoRef.current;
        if (!v || v.readyState < 2) { await sleep(200); continue; }
        try {
          if (mode === "gemini") await geminiOnce(); else await localOnce();
        } catch {
          await sleep(500);
        }
        if (!stopped) await sleep(0); // let the page breathe between frames
      }
    })();

    return () => { stopped = true; clearCanvas(); };
  }, [mode, cameraReady, loadModel, record]);

  // ---------- QR code of this page's own address ----------
  useEffect(() => {
    if (!showQR) return;
    QRCode.toDataURL(window.location.href, { width: 512, margin: 2 })
      .then(setQrImage)
      .catch(() => setQrImage(""));
  }, [showQR]);

  // ---------- scoring ----------
  const canJudge = Boolean(result && result.mode === mode && !result.error && (result.text || result.items));
  const tally = (right) => {
    setStats((s) => ({
      ...s,
      [mode]: {
        ...s[mode],
        right: s[mode].right + (right ? 1 : 0),
        wrong: s[mode].wrong + (right ? 0 : 1),
      },
    }));
    setSaved(true);
    setTimeout(() => setSaved(false), 700);
  };

  const avgMs = (s) => (s.runs ? s.totalMs / s.runs : null);
  const makeCsv = () => {
    const rows = [["model", "load_ms", "runs", "avg_ms", "right", "wrong", "accuracy_percent"]];
    MODES.forEach((m) => {
      const s = stats[m.id];
      const a = avgMs(s);
      const judged = s.right + s.wrong;
      rows.push([
        m.label,
        s.loadMs ?? "",
        s.runs,
        a ? Math.round(a) : "",
        s.right,
        s.wrong,
        judged ? Math.round((100 * s.right) / judged) : "",
      ]);
    });
    return (
      rows.map((r) => r.join(",")).join("\n") +
      `\n# date,${new Date().toISOString()}\n# device,"${navigator.userAgent}"\n`
    );
  };
  const copyCsv = async () => {
    try {
      await navigator.clipboard.writeText(makeCsv());
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* the text box below can be copied by hand */ }
  };
  const resetStats = () => {
    recentRef.current = {};
    setLive(null);
    setStats((s) => ({
      coco: { ...emptyStats(), loadMs: s.coco.loadMs },
      mobilenet: { ...emptyStats(), loadMs: s.mobilenet.loadMs },
      gemini: emptyStats(),
    }));
  };

  // ---------- what to show on screen ----------
  const current = MODES.find((m) => m.id === mode);
  const fresh = result && result.mode === mode ? result : null;
  const loadingModel = mode !== "gemini" && modelState[mode] !== "ready";
  const chip =
    live && live.id === mode
      ? mode === "gemini"
        ? `${(live.ms / 1000).toFixed(1)} s per answer`
        : `${Math.round(live.ms)} ms · ${(1000 / live.ms).toFixed(0)} FPS`
      : "";

  return (
    <div className={styles.app}>
      <video ref={videoRef} className={styles.video} playsInline muted autoPlay />
      <canvas ref={canvasRef} className={styles.canvas} />
      <canvas ref={grabRef} style={{ display: "none" }} />

      <div className={styles.topBar}>
        <div>
          <div className={styles.title}>iGuide Model Tester</div>
          {chip && <div className={styles.chip}>{chip}</div>}
        </div>
        <div className={styles.topButtons}>
          <button className={styles.smallBtn} onClick={() => setShowStats(true)}>Results</button>
          <button className={styles.smallBtn} onClick={() => setShowQR(true)}>QR</button>
        </div>
      </div>

      {cameraError && <div className={styles.error}>{cameraError}</div>}

      {!cameraError && (
        <div className={styles.card}>
          <div className={styles.cardHead}>
            <strong>{current.label}</strong>
            <span>{current.blurb}</span>
          </div>

          <div className={styles.cardBody}>
            {loadingModel && <p className={styles.muted}>Loading the {current.label} model…</p>}

            {!loadingModel && !fresh && <p className={styles.muted}>Waiting for the first result…</p>}

            {!loadingModel && fresh && mode === "coco" && (
              fresh.items.length ? (
                fresh.items.slice(0, 5).map((it, i) => (
                  <div key={i} className={styles.row}>
                    <span>{it.label}</span><span>{Math.round(it.score * 100)}%</span>
                  </div>
                ))
              ) : <p className={styles.muted}>No object found above 50%.</p>
            )}

            {!loadingModel && fresh && mode === "mobilenet" && fresh.items.map((it, i) => (
              <div key={i} className={styles.barRow}>
                <div className={styles.barLabel}>
                  <span>{it.label}</span><span>{Math.round(it.score * 100)}%</span>
                </div>
                <div className={styles.bar}><div style={{ width: `${Math.round(it.score * 100)}%` }} /></div>
              </div>
            ))}

            {fresh && mode === "gemini" && (
              fresh.error ? <p className={styles.errorText}>{fresh.error}</p>
              : <p className={styles.sentence}>{fresh.text || "Analysing the picture…"}{fresh.busy && fresh.text ? " …" : ""}</p>
            )}
          </div>

          <div className={styles.judge}>
            <span className={styles.muted}>{saved ? "Saved" : "Is this right for what the camera sees?"}</span>
            <div>
              <button className={styles.yes} disabled={!canJudge} onClick={() => tally(true)}>Right</button>
              <button className={styles.no} disabled={!canJudge} onClick={() => tally(false)}>Wrong</button>
            </div>
          </div>
        </div>
      )}

      <div className={styles.bottomBar}>
        {MODES.map((m) => (
          <button
            key={m.id}
            className={`${styles.modeBtn} ${mode === m.id ? styles.modeActive : ""}`}
            onClick={() => setMode(m.id)}
          >
            {m.label}
            {m.id !== "gemini" && modelState[m.id] === "loading" && <small>loading…</small>}
            {m.id !== "gemini" && modelState[m.id] === "error" && <small>failed</small>}
          </button>
        ))}
      </div>

      {showQR && (
        <div className={styles.overlay} onClick={() => setShowQR(false)}>
          <div className={styles.modal} onClick={(e) => e.stopPropagation()}>
            <h3>Scan to open this tester</h3>
            {qrImage ? <img src={qrImage} alt="QR code" className={styles.qr} /> : <p>Making the code…</p>}
            <p className={styles.url}>{window.location.href}</p>
            <button className={styles.smallBtn} onClick={() => setShowQR(false)}>Close</button>
          </div>
        </div>
      )}

      {showStats && (
        <div className={styles.overlay} onClick={() => setShowStats(false)}>
          <div className={styles.modal} onClick={(e) => e.stopPropagation()}>
            <h3>Measured results (this session)</h3>
            {MODES.map((m) => {
              const s = stats[m.id];
              const a = avgMs(s);
              const judged = s.right + s.wrong;
              return (
                <div key={m.id} className={styles.statBlock}>
                  <strong>{m.label}</strong>
                  <div>Load time: {s.loadMs != null ? `${(s.loadMs / 1000).toFixed(1)} s` : m.id === "gemini" ? "n/a (cloud)" : "not loaded yet"}</div>
                  <div>{m.id === "gemini" ? "Answers" : "Frames"}: {s.runs}</div>
                  <div>{m.id === "gemini" ? "Average time per answer" : "Average time per frame"}: {a ? `${Math.round(a)} ms` : "-"}</div>
                  <div>Right / Wrong: {s.right} / {s.wrong}{judged ? ` (${Math.round((100 * s.right) / judged)}% right)` : ""}</div>
                </div>
              );
            })}
            <p className={styles.note}>
              Speed numbers are measured on this device and network. Right/Wrong is your own quick
              judgement of each result, so treat it as informal.
            </p>
            <textarea className={styles.csv} readOnly value={makeCsv()} />
            <div className={styles.modalButtons}>
              <button className={styles.smallBtn} onClick={copyCsv}>{copied ? "Copied" : "Copy CSV"}</button>
              <button className={styles.smallBtn} onClick={resetStats}>Reset counts</button>
              <button className={styles.smallBtn} onClick={() => setShowStats(false)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
