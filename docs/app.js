/* Driver drowsiness demo: YOLOv5 (ONNX) in the browser + optional reviewed corrections via Supabase. */
(() => {
  "use strict";
  const CFG = Object.assign({ SUPABASE_URL: "", SUPABASE_PUBLISHABLE_KEY: "", ALERT_SECONDS: 2, CONFIDENCE: 0.5, CONTACT: "" },
    window.DEMO_CONFIG || {});
  const CLASSES = ["awake", "drowsy"];
  const COLORS = { awake: "#2b8a3e", drowsy: "#e03131" };
  const SIZE = 320, IOU = 0.45, MAX_SENDS = 5;
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- model
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation, so no threads
  let session = null;

  async function loadModel() {
    if (session) return session;
    const bar = $("progress"), fill = bar.firstElementChild;
    bar.classList.remove("hidden");
    setStatus("Downloading model…");
    const res = await fetch("model/best.onnx");
    if (!res.ok) throw new Error("model download failed: " + res.status);
    const total = +res.headers.get("content-length") || 28e6;
    const reader = res.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      fill.style.width = Math.min(100, (got / total) * 100).toFixed(0) + "%";
    }
    const buf = new Uint8Array(got); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    setStatus("Starting model…");
    session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
    bar.classList.add("hidden");
    return session;
  }

  const lb = document.createElement("canvas"); lb.width = lb.height = SIZE;
  const lbCtx = lb.getContext("2d", { willReadFrequently: true });
  const input = new Float32Array(3 * SIZE * SIZE);

  /** Detect faces in a drawable (video or canvas) of size w x h. Boxes are in source pixels, best first. */
  async function detect(src, w, h) {
    const r = Math.min(SIZE / w, SIZE / h), nw = Math.round(w * r), nh = Math.round(h * r);
    const left = Math.floor((SIZE - nw) / 2), top = Math.floor((SIZE - nh) / 2);
    lbCtx.fillStyle = "rgb(114,114,114)"; lbCtx.fillRect(0, 0, SIZE, SIZE);
    lbCtx.drawImage(src, 0, 0, w, h, left, top, nw, nh);
    const px = lbCtx.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE;
    for (let i = 0; i < n; i++) {
      input[i] = px[i * 4] / 255; input[i + n] = px[i * 4 + 1] / 255; input[i + 2 * n] = px[i * 4 + 2] / 255;
    }
    const feeds = {}; feeds[session.inputNames[0]] = new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]);
    const out = (await session.run(feeds))[session.outputNames[0]];
    const d = out.data, stride = out.dims[2], rows = out.dims[1];
    let cand = [];
    for (let i = 0; i < rows; i++) {
      const o = i * stride, obj = d[o + 4];
      if (obj < CFG.CONFIDENCE) continue;
      let best = 0, bi = 0;
      for (let c = 0; c < stride - 5; c++) { const s = d[o + 5 + c] * obj; if (s > best) { best = s; bi = c; } }
      if (best < CFG.CONFIDENCE) continue;
      const cx = d[o], cy = d[o + 1], bw = d[o + 2], bh = d[o + 3];
      cand.push({ cls: CLASSES[bi], conf: best,
        box: [(cx - bw / 2 - left) / r, (cy - bh / 2 - top) / r, (cx + bw / 2 - left) / r, (cy + bh / 2 - top) / r] });
    }
    cand.sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const c of cand) if (keep.every((k) => iou(k.box, c.box) < IOU)) keep.push(c);
    for (const k of keep) k.box = [Math.max(0, k.box[0]), Math.max(0, k.box[1]), Math.min(w, k.box[2]), Math.min(h, k.box[3])];
    return keep;
  }
  function iou(a, b) {
    const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = iw * ih, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return u > 0 ? inter / u : 0;
  }

  /** Draw a (mirrored) frame plus a box. box is in un-mirrored source pixels. */
  function drawFrame(ctx, src, w, h, det, mirror = true) {
    ctx.canvas.width = w; ctx.canvas.height = h;
    ctx.save();
    if (mirror) { ctx.translate(w, 0); ctx.scale(-1, 1); }
    ctx.drawImage(src, 0, 0, w, h);
    ctx.restore();
    if (!det) return;
    let [x1, y1, x2, y2] = det.box;
    if (mirror) [x1, x2] = [w - x2, w - x1];
    const t = Math.max(2, Math.round(Math.min(w, h) / 160)), color = COLORS[det.cls] || "#f59f00";
    ctx.lineWidth = t; ctx.strokeStyle = color; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = det.conf != null ? `${det.cls} ${(det.conf * 100).toFixed(0)}%` : det.cls;
    ctx.font = `bold ${Math.max(14, t * 7)}px system-ui, sans-serif`;
    const tw = ctx.measureText(label).width, th = Math.max(14, t * 7) + 8;
    ctx.fillStyle = color; ctx.fillRect(x1, Math.max(0, y1 - th), tw + 10, th);
    ctx.fillStyle = "#fff"; ctx.fillText(label, x1 + 5, Math.max(th - 6, y1 - 6));
  }

  // ---------------------------------------------------------------- live demo
  const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
  let stream = null, running = false, drowsySince = null, lastDet = null, beepTimer = null, audio = null;

  function setStatus(text, cls = "") { const s = $("status"); s.textContent = text; s.className = "status " + cls; }

  function beep(on) {
    if (!on) { clearInterval(beepTimer); beepTimer = null; return; }
    if (beepTimer || !$("sound").checked) return;
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const once = () => {
      if (!$("sound").checked) return;
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = 880; o.connect(g); g.connect(audio.destination);
      g.gain.setValueAtTime(0.25, audio.currentTime); g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.35);
      o.start(); o.stop(audio.currentTime + 0.35);
    };
    once(); beepTimer = setInterval(once, 600);
  }

  async function start() {
    $("startBtn").disabled = true;
    try {
      if (!window.isSecureContext || !navigator.mediaDevices) throw new Error("The camera needs an https:// page.");
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
      video.srcObject = stream; await video.play();
      if (audio) audio.resume();
      await loadModel();
      $("placeholder").classList.add("hidden");
      running = true; $("stopBtn").disabled = false; $("snapBtn").disabled = false; $("snapHint").textContent = "";
      loop();
    } catch (e) {
      console.error(e);
      setStatus(e.name === "NotAllowedError" ? "Camera permission was denied. Allow it in your browser's address bar and try again."
        : "Could not start: " + e.message, "drowsy");
      $("startBtn").disabled = false;
      if (stream) stream.getTracks().forEach((t) => t.stop());
    }
  }

  function stop() {
    running = false; beep(false);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null; $("startBtn").disabled = false; $("stopBtn").disabled = true; $("snapBtn").disabled = true;
    setStatus("Stopped");
  }

  let frames = 0, fpsT = performance.now();
  async function loop() {
    if (!running) return;
    const w = video.videoWidth, h = video.videoHeight;
    if (w && h) {
      const dets = await detect(video, w, h);
      const top = dets[0] || null; lastDet = top;
      drawFrame(octx, video, w, h, top);
      const now = performance.now();
      if (top && top.cls === "drowsy") drowsySince = drowsySince || now; else drowsySince = null;
      const held = drowsySince ? (now - drowsySince) / 1000 : 0;
      if (held >= CFG.ALERT_SECONDS) { setStatus(`⚠️ DROWSY for ${held.toFixed(0)}s: PULL OVER AND REST`, "alert"); beep(true); }
      else { beep(false); setStatus(top ? `${top.cls} (${(top.conf * 100).toFixed(0)}%)` : "No face found. Face the camera in good light.", top ? top.cls : ""); }
      frames++;
      if (now - fpsT > 1000) { $("fps").textContent = `${frames} fps`; frames = 0; fpsT = now; }
    }
    requestAnimationFrame(loop);
  }

  $("startBtn").onclick = start;
  $("stopBtn").onclick = stop;
  $("sound").onchange = () => { if (!$("sound").checked) beep(false); };

  // ---------------------------------------------------------------- corrections
  const snapCanvas = $("snapCanvas"), sctx = snapCanvas.getContext("2d");
  const raw = document.createElement("canvas"); // un-mirrored snapshot, this is what gets uploaded
  let snapGuess = null, userBox = null; // userBox: normalised [x1,y1,x2,y2] in un-mirrored coords

  function currentClass() { const r = document.querySelector('input[name="cls"]:checked'); return r ? r.value : null; }
  function redrawSnap() {
    if (!raw.width) return;
    const w = raw.width, h = raw.height;
    const det = userBox ? { cls: currentClass() || "?", box: [userBox[0] * w, userBox[1] * h, userBox[2] * w, userBox[3] * h] } : null;
    drawFrame(sctx, raw, w, h, det);
  }

  $("snapBtn").onclick = async () => {
    const w = video.videoWidth, h = video.videoHeight;
    raw.width = w; raw.height = h; raw.getContext("2d").drawImage(video, 0, 0, w, h);
    const dets = await detect(raw, w, h);
    snapGuess = dets[0] ? { class: dets[0].cls, conf: +dets[0].conf.toFixed(3), box_norm_xyxy: dets[0].box.map((v, i) => +(v / (i % 2 ? h : w)).toFixed(4)) } : null;
    userBox = snapGuess ? snapGuess.box_norm_xyxy.slice() : [0.3, 0.15, 0.7, 0.85];
    document.querySelectorAll('input[name="cls"]').forEach((r) => { r.checked = snapGuess ? r.value === (snapGuess.class === "awake" ? "drowsy" : "awake") : false; });
    $("guessText").textContent = snapGuess
      ? `The model said “${snapGuess.class}” (${(snapGuess.conf * 100).toFixed(0)}%). I've pre-selected the other answer; change it if needed. Drag on the photo to redraw the box.`
      : "The model found no face. Pick the right answer and drag on the photo to draw a box around your face.";
    $("fixArea").classList.remove("hidden"); $("receipt").classList.add("hidden"); $("sendMsg").textContent = "";
    redrawSnap();
    snapCanvas.scrollIntoView({ behavior: "smooth", block: "center" });
  };
  document.querySelectorAll('input[name="cls"]').forEach((r) => (r.onchange = redrawSnap));

  // Drag to draw a box. Canvas shows a mirrored image, so flip x back to un-mirrored coordinates.
  let dragStart = null;
  function canvasPoint(ev) {
    const rect = snapCanvas.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height));
    return [1 - x, y];
  }
  snapCanvas.addEventListener("pointerdown", (ev) => { dragStart = canvasPoint(ev); snapCanvas.setPointerCapture(ev.pointerId); });
  snapCanvas.addEventListener("pointermove", (ev) => {
    if (!dragStart) return;
    const p = canvasPoint(ev);
    userBox = [Math.min(dragStart[0], p[0]), Math.min(dragStart[1], p[1]), Math.max(dragStart[0], p[0]), Math.max(dragStart[1], p[1])];
    redrawSnap();
  });
  snapCanvas.addEventListener("pointerup", () => { dragStart = null; });

  // Consent text (kept in sync with CONSENT.md in the repo).
  $("consentText").innerHTML = `
    <p><b>What you share.</b> One photo of your face, the answer you picked, the box you drew, the model's guess and the time.
    No name, email, account or location. The photo is re-saved, which removes hidden data such as GPS.</p>
    <p><b>Why.</b> To retrain this detector so it works for more faces than the one person it was trained on.</p>
    <p><b>Who sees it.</b> Only the project owner, who reviews each photo by hand. Rejected photos are deleted.
    Approved photos become training data for this model. They are never published.</p>
    <p><b>Where.</b> In a private storage bucket (Supabase) that only the owner can open. This page can add photos but cannot read them.</p>
    <p><b>How long.</b> Unreviewed photos are deleted after 30 days. Approved photos are kept while the project runs, unless you delete yours.</p>
    <p><b>Your choice.</b> Optional. You can delete your photo any time in section 3 with the ID and code you'll get.
    It is removed from the queue and training data at once, and the file is erased the next time the owner opens the review tool.
    A model already trained with your photo can't “unlearn” it, but it won't be used for any later training.</p>
    <p><b>Who can take part.</b> Adults (18+) only, and only your own face.</p>
    ${CFG.CONTACT ? `<p>Questions, or removal without a code: <a href="${encodeURI(CFG.CONTACT)}" rel="noopener">contact the owner</a>.</p>` : ""}`;

  function sessionCount(delta = 0) {
    try { const n = +(sessionStorage.getItem("sends") || 0) + delta; if (delta) sessionStorage.setItem("sends", n); return n; }
    catch { return 0; }
  }
  const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  function randHex(n) { const a = new Uint8Array(n); crypto.getRandomValues(a); return hex(a); }
  function newId() {
    const d = new Date(), p = (v) => String(v).padStart(2, "0");
    return `${d.getUTCFullYear()}${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}-${p(d.getUTCHours())}${p(d.getUTCMinutes())}${p(d.getUTCSeconds())}-${randHex(4)}`;
  }
  function newCode() { const a = new Uint8Array(9); crypto.getRandomValues(a); return btoa(String.fromCharCode(...a)).replace(/\+/g, "-").replace(/\//g, "_"); }
  async function sha256Hex(s) { return hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s))); }

  /** Call Supabase with the publishable key. Retries once with an Authorization header for older key styles. */
  async function supa(path, opts) {
    const key = CFG.SUPABASE_PUBLISHABLE_KEY, base = CFG.SUPABASE_URL.replace(/\/$/, "");
    const h = Object.assign({ apikey: key }, opts.headers || {});
    if (key.startsWith("eyJ")) h.Authorization = "Bearer " + key;
    let res = await fetch(base + path, Object.assign({}, opts, { headers: h }));
    if ((res.status === 401 || res.status === 403) && !h.Authorization) {
      res = await fetch(base + path, Object.assign({}, opts, { headers: Object.assign({}, h, { Authorization: "Bearer " + key }) }));
    }
    return res;
  }

  function toJpeg() {
    const s = Math.min(1, 1280 / Math.max(raw.width, raw.height));
    const c = document.createElement("canvas"); c.width = Math.round(raw.width * s); c.height = Math.round(raw.height * s);
    c.getContext("2d").drawImage(raw, 0, 0, c.width, c.height);
    return new Promise((ok) => c.toBlob(ok, "image/jpeg", 0.9));
  }

  $("sendBtn").onclick = async () => {
    const msg = $("sendMsg"), cls = currentClass();
    if (!CFG.SUPABASE_URL || !CFG.SUPABASE_PUBLISHABLE_KEY) { msg.textContent = "Sending corrections isn't set up on this copy of the demo yet."; return; }
    if (!cls) { msg.textContent = "Pick the right answer first."; return; }
    if (!$("consent").checked) { msg.textContent = "Please tick the consent box first. Nothing was sent."; return; }
    if (!userBox || userBox[2] - userBox[0] < 0.05 || userBox[3] - userBox[1] < 0.05) { msg.textContent = "Draw a box around your face first."; return; }
    if (sessionCount() >= MAX_SENDS) { msg.textContent = `Thanks! ${MAX_SENDS} photos is the limit for one visit.`; return; }
    $("sendBtn").disabled = true; msg.textContent = "Sending…";
    try {
      const id = newId(), code = newCode();
      const up = await supa(`/storage/v1/object/submissions/pending/${id}.jpg`, {
        method: "POST", headers: { "Content-Type": "image/jpeg", "x-upsert": "false" }, body: await toJpeg() });
      if (!up.ok) throw new Error("photo upload failed (" + up.status + ")");
      const row = await supa("/rest/v1/submissions", {
        method: "POST", headers: { "Content-Type": "application/json", Prefer: "return=minimal" },
        body: JSON.stringify({ id, class: cls, box_norm_xyxy: userBox.map((v) => +v.toFixed(5)), model_guess: snapGuess,
          consent: { accepted: true, text_version: "v1", page: location.origin + location.pathname },
          delete_code_sha256: await sha256Hex(code), created_at: new Date().toISOString() }) });
      if (!row.ok) throw new Error("saving the label failed (" + row.status + ")");
      sessionCount(1);
      msg.textContent = "";
      const rc = $("receipt");
      rc.innerHTML = `✅ Sent for review. Thank you!<br><b>Save these to delete your photo later:</b><br>
        Submission ID: <code>${id}</code><br>Delete code: <code>${code}</code><br>
        <span class="muted">This code is shown only once and can't be recovered.</span>`;
      rc.classList.remove("hidden"); $("consent").checked = false;
    } catch (e) {
      console.error(e); msg.textContent = "Sorry, sending failed: " + e.message + ". Please try again later.";
    } finally { $("sendBtn").disabled = false; }
  };

  $("delBtn").onclick = async () => {
    const out = $("delMsg");
    if (!CFG.SUPABASE_URL) { out.textContent = "Corrections aren't set up on this copy of the demo."; return; }
    const id = $("delId").value.trim(), code = $("delCode").value.trim();
    if (!/^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$/.test(id) || !code) { out.textContent = "Enter the submission ID and delete code exactly as shown."; return; }
    $("delBtn").disabled = true;
    try {
      const res = await supa("/rest/v1/rpc/delete_submission", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ p_id: id, p_code: code }) });
      const ok = res.ok && (await res.json()) === true;
      out.textContent = ok ? "🗑️ Done. Your photo is out of the queue and training data, and the file will be erased at the next review."
        : "No submission matched that ID and code.";
    } catch (e) { out.textContent = "Could not reach the server: " + e.message; }
    finally { $("delBtn").disabled = false; }
  };

  // Footer link to the GitHub repo when served from <user>.github.io/<repo>/
  const m = location.hostname.match(/^([^.]+)\.github\.io$/);
  if (m) {
    const repo = location.pathname.split("/").filter(Boolean)[0];
    $("repoLink").innerHTML = `<a href="https://github.com/${m[1]}/${repo || m[1] + ".github.io"}">Source code on GitHub</a>`;
  }
})();
