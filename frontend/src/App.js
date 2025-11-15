import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";

// ==============================
// Decopy-style AI Image Detector
// Single-file React component
// - Drag & drop / click to upload
// - Paste from clipboard
// - Image URL input
// - Preview + result card w/ progress
// - Confidence bars + explanation heatmap toggle
// - Minimal history of last 5 checks
// - Fully responsive, Tailwind-based
// ==============================

// Helper: fake delay to let progress animate smoothly
const wait = (ms) => new Promise((res) => setTimeout(res, ms));

export default function App() {
  const [file, setFile] = useState(null);
  const [imageSrc, setImageSrc] = useState(null); // blob/object URL or remote URL
  const [dragActive, setDragActive] = useState(false);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [error, setError] = useState("");
  const [urlInput, setUrlInput] = useState("");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [history, setHistory] = useState([]);
  const inputRef = useRef(null);

  const API_BASE = import.meta?.env?.VITE_API_BASE || "http://127.0.0.1:8000";

  const resetState = () => {
    setResult(null);
    setExplanation(null);
    setError("");
    setProgress(0);
  };

  const handleFiles = useCallback((files) => {
    const f = files?.[0];
    if (!f) return;
    resetState();
    setFile(f);
    setImageSrc(URL.createObjectURL(f));
  }, []);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files);
      e.dataTransfer.clearData();
    }
  }, [handleFiles]);

  const onPaste = useCallback(async (e) => {
    if (!e.clipboardData) return;
    const items = e.clipboardData.items;
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const pastedFile = item.getAsFile();
        if (pastedFile) {
          handleFiles([pastedFile]);
          return;
        }
      }
      if (item.kind === "string") {
        item.getAsString((text) => {
          const maybeUrl = text.trim();
          if (/^https?:\/\//i.test(maybeUrl) && /(\.jpg|\.jpeg|\.png|\.webp|\?)/i.test(maybeUrl)) {
            setUrlInput(maybeUrl);
          }
        });
      }
    }
  }, [handleFiles]);

  useEffect(() => {
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [onPaste]);

  // Smooth progress animation while waiting
  const animateProgress = async () => {
    setProgress(0);
    for (let p = 0; p <= 88; p += 4) {
      setProgress(p);
      await wait(80);
    }
  };

  const analyzeWithFile = async (blobOrFile) => {
    const formData = new FormData();
    formData.append("file", blobOrFile);
    const url = `${API_BASE}/predict/`;
    const res = await axios.post(url, formData, { headers: { "Content-Type": "multipart/form-data" } });
    return res.data;
  };

  const fetchBlobFromUrl = async (url) => {
    const response = await fetch(url, { mode: "cors" });
    const blob = await response.blob();
    return new File([blob], `from-url-${Date.now()}.jpg`, { type: blob.type || "image/jpeg" });
  };

  const handleAnalyze = async () => {
    try {
      setLoading(true);
      setError("");
      setResult(null);
      setExplanation(null);
      animateProgress();

      let toSendFile = file;
      let previewSrc = imageSrc;

      // If user provided URL instead of file
      if (!toSendFile && urlInput) {
        const fetched = await fetchBlobFromUrl(urlInput);
        toSendFile = fetched;
        previewSrc = urlInput;
        setImageSrc(previewSrc);
        setFile(fetched);
      }

      if (!toSendFile) {
        setError("Please upload an image or paste a URL.");
        setLoading(false);
        return;
      }

      const data = await analyzeWithFile(toSendFile);

      // finish progress nicely
      for (let p = 88; p <= 100; p += 4) {
        setProgress(p);
        await wait(30);
      }

      setResult({
        prediction: data?.prediction,
        fake_confidence: data?.fake_confidence,
        real_confidence: data?.real_confidence,
      });
      if (data?.explanation_image) {
        setExplanation(`data:image/jpeg;base64,${data.explanation_image}`);
      }
      setHistory((h) => [{
        id: Date.now(),
        src: previewSrc,
        prediction: data?.prediction,
        fake: data?.fake_confidence,
        real: data?.real_confidence,
      }, ...h].slice(0, 5));
    } catch (e) {
      console.error(e);
      setError("Could not connect to backend. Make sure the server is running and CORS allows this origin.");
    } finally {
      setLoading(false);
    }
  };

  const ConfidenceBar = ({ label, value, tone }) => (
    <div className="w-full">
      <div className="flex justify-between text-xs text-gray-600 mb-1">
        <span>{label}</span>
        <span>{Number(value || 0).toFixed(2)}%</span>
      </div>
      <div className="w-full h-2 rounded-full bg-gray-200 overflow-hidden">
        <div
          className={`h-2 ${tone} transition-all duration-500`}
          style={{ width: `${Math.min(100, Math.max(0, value || 0))}%` }}
        />
      </div>
    </div>
  );

  const resultTone = useMemo(() => {
    if (!result) return "";
    return result.prediction === "Fake" ? "text-red-600" : "text-green-600";
  }, [result]);

  return (
    <div className="min-h-screen w-full bg-gradient-to-br from-indigo-50 to-sky-100 flex flex-col">
      {/* Header */}
      <header className="w-full border-b border-gray-200 bg-white/70 backdrop-blur z-10">
        <div className="max-w-6xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-xl bg-indigo-600"></div>
            <h1 className="text-xl font-semibold text-gray-900">AI Image Detector</h1>
          </div>
          <div className="hidden md:flex items-center gap-6 text-sm text-gray-600">
            <span>Paste (Ctrl+V)</span>
            <span>Drag & Drop</span>
            <span>URL Upload</span>
          </div>
        </div>
      </header>

      {/* Main */}
      <main className="flex-1 w-full">
        <div className="max-w-6xl mx-auto px-4 py-8 grid md:grid-cols-2 gap-6">

          {/* Left: Uploader */}
          <section>
            {/* URL Bar */}
            <div className="mb-4 flex gap-2">
              <input
                type="text"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="Paste image URL (https://...)"
                className="flex-1 rounded-xl border border-gray-300 px-4 py-2 outline-none focus:ring-2 focus:ring-indigo-500"
              />
              <button
                onClick={() => inputRef.current?.click()}
                className="rounded-xl px-4 py-2 bg-white border border-gray-300 hover:bg-gray-50"
              >
                Browse
              </button>
              <input
                ref={inputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => handleFiles(e.target.files)}
              />
            </div>

            {/* Dropzone */}
            <div
              onDragEnter={() => setDragActive(true)}
              onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
              onDragLeave={() => setDragActive(false)}
              onDrop={onDrop}
              className={`relative border-2 border-dashed rounded-2xl p-6 transition-all ${dragActive ? "border-indigo-500 bg-indigo-50" : "border-gray-300 bg-white"}`}
            >
              {!imageSrc ? (
                <div className="flex flex-col items-center justify-center text-center text-gray-600 gap-2">
                  <div className="h-14 w-14 rounded-2xl bg-gray-100" />
                  <p className="font-medium">Drag & drop an image here</p>
                  <p className="text-sm">or click Browse above • you can also paste from clipboard</p>
                </div>
              ) : (
                <div className="flex flex-col gap-3">
                  <img
                    src={imageSrc}
                    alt="preview"
                    className="w-full max-h-[420px] object-contain rounded-xl bg-gray-50"
                  />
                  <div className="flex items-center gap-2 text-xs text-gray-600">
                    <span className="px-2 py-1 bg-gray-100 rounded-md">{file?.name || "Remote Image"}</span>
                    <button
                      className="px-2 py-1 rounded-md bg-white border hover:bg-gray-50"
                      onClick={() => { setFile(null); setImageSrc(null); resetState(); }}
                    >
                      Remove
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Analyze button + progress */}
            <div className="mt-4 flex items-center gap-3">
              <button
                onClick={handleAnalyze}
                disabled={loading || (!file && !urlInput)}
                className="px-5 py-2.5 rounded-xl bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:bg-gray-300"
              >
                {loading ? "Analyzing..." : "Analyze Image"}
              </button>
              {loading && (
                <div className="flex-1 h-2 bg-gray-200 rounded-full overflow-hidden">
                  <div className="h-full bg-gradient-to-r from-indigo-600 to-purple-600" style={{ width: `${progress}%` }} />
                </div>
              )}
            </div>

            {error && (
              <div className="mt-3 text-sm text-red-600 bg-red-50 border border-red-200 rounded-xl p-3">
                {error}
              </div>
            )}
          </section>

          {/* Right: Result Card */}
          <section>
            <div className="bg-white rounded-2xl shadow-sm border border-gray-200 p-5">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-lg font-semibold text-gray-900">Result</h2>
                {result && (
                  <span className={`text-sm font-medium ${resultTone}`}>
                    {result.prediction}
                  </span>
                )}
              </div>

              {!result ? (
                <p className="text-gray-500 text-sm">Upload an image and click Analyze to see the result here.</p>
              ) : (
                <div className="flex flex-col gap-4">
                  <div className="grid grid-cols-2 gap-3">
                    <ConfidenceBar label="Real Confidence" value={result.real_confidence} tone="bg-emerald-500" />
                    <ConfidenceBar label="Fake Confidence" value={result.fake_confidence} tone="bg-red-500" />
                  </div>

                  {explanation && (
                    <div>
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-medium text-gray-800">Explanation heatmap</h3>
                        <label className="inline-flex items-center gap-2 text-xs text-gray-600 cursor-pointer">
                          <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
                          <span>Show</span>
                        </label>
                      </div>
                      {showHeatmap && (
                        <img src={explanation} alt="heatmap" className="mt-2 w-full rounded-lg border bg-gray-50" />
                      )}
                    </div>
                  )}

                  <div className="text-xs text-gray-500">
                    Model: CLIP ViT-B/16 (embeddings) + custom binary head • Endpoint: {API_BASE}/predict/
                  </div>
                </div>
              )}
            </div>

            {/* History */}
            {history.length > 0 && (
              <div className="mt-4 bg-white rounded-2xl shadow-sm border border-gray-200 p-4">
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-sm font-semibold text-gray-800">Recent checks</h3>
                  <button className="text-xs text-gray-500 hover:text-gray-700" onClick={() => setHistory([])}>Clear</button>
                </div>
                <div className="grid grid-cols-5 gap-2">
                  {history.map((h) => (
                    <div key={h.id} className="group relative">
                      <img src={h.src} alt="hist" className="h-20 w-full object-cover rounded-lg border" />
                      <div className="absolute inset-0 rounded-lg bg-black/0 group-hover:bg-black/40 transition flex items-end justify-center text-[10px]">
                        <span className={`m-1 px-1.5 py-0.5 rounded ${h.prediction === "Fake" ? "bg-red-500 text-white" : "bg-emerald-500 text-white"}`}>
                          {h.prediction}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      </main>

      {/* Footer */}
      <footer className="py-6 text-center text-xs text-gray-500">
        Built for you • Paste / Drop / URL • Works with your FastAPI backend
      </footer>
    </div>
  );
}
