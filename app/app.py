"""Owner tool: the review queue (and a local copy of the demo) as a Gradio app on your PC.

The public demo is the static page in ../docs (runs in the visitor's browser). This app is for you:
  4. Review     approve (joins training data) or reject (deleted) the corrections visitors sent
  1-3           the same demo, correction form and delete tab, handy for testing on your own PC

Run:   pip install -r requirements.txt
       set SUPABASE_URL, SUPABASE_SECRET_KEY and ADMIN_PASSWORD (see ../HOSTING_GUIDE.md), then
       python app.py          -> open http://127.0.0.1:7860 and use the "Review" tab
Without SUPABASE_* it uses a local ./submissions folder instead.
Settings (environment variables):
  ADMIN_PASSWORD       required for the Review tab
  SUPABASE_URL         your project URL, e.g. https://abcd.supabase.co
  SUPABASE_SECRET_KEY  the secret / service_role key. PC only: never commit it or put it in the web page
  MODEL_PATH           defaults to ../docs/model/best.onnx (the same file the website uses)
  ALERT_SECONDS        seconds of continuous "drowsy" before the alert (default 2)
"""
from __future__ import annotations

import hmac
import os
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from detector import CLASSES, Detection, Detector, draw
from storage import open_store

HERE = Path(__file__).parent
ALERT_SECONDS = float(os.environ.get("ALERT_SECONDS", "2"))
MAX_SUBMISSIONS_PER_SESSION = 5
MAX_PENDING = int(os.environ.get("MAX_PENDING", "500"))  # stops the queue being flooded


def load_model_path() -> str:
    return os.environ.get("MODEL_PATH", str(HERE.parent / "docs" / "model" / "best.onnx"))


detector = Detector(load_model_path(), conf=float(os.environ.get("CONF", "0.5")))
store = open_store()

CONSENT_TEXT = (HERE / "CONSENT.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------- helpers
def to_jpeg(rgb: np.ndarray, max_side: int = 1280) -> bytes:
    """Shrink and re-encode. Re-encoding drops EXIF data such as GPS location."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def pct_box_to_px(img, l, t, r, b):
    h, w = img.shape[:2]
    l, r = sorted((l, r))
    t, b = sorted((t, b))
    return (l / 100 * w, t / 100 * h, r / 100 * w, b / 100 * h)


def preview(img, cls, l, t, r, b):
    if img is None:
        return None
    return draw(img, [Detection(cls or "awake", 1.0, pct_box_to_px(img, l, t, r, b))])


def check_password(pw: str) -> bool:
    real = os.environ.get("ADMIN_PASSWORD", "")
    ok = bool(real) and hmac.compare_digest(pw or "", real)
    if not ok:
        time.sleep(1.0)  # slows down guessing
    return ok


# ---------------------------------------------------------------- tab 1: live
def live_step(frame, state):
    state = state or {"drowsy_since": None}
    if frame is None:
        return None, "", state
    dets = detector.predict(frame)
    top = dets[0] if dets else None
    now = time.time()
    if top and top.cls == "drowsy":
        state["drowsy_since"] = state["drowsy_since"] or now
    else:
        state["drowsy_since"] = None
    held = now - state["drowsy_since"] if state["drowsy_since"] else 0.0
    if held >= ALERT_SECONDS:
        status = f'<div class="alert">⚠️ DROWSY for {held:.0f}s: PULL OVER AND REST</div>'
    elif top:
        status = f'<div class="ok">{top.cls} ({top.conf:.0%})</div>'
    else:
        status = '<div class="none">No face found. Face the camera in good light.</div>'
    return draw(frame, dets[:1]), status, state


# ---------------------------------------------------------------- tab 2: corrections
def on_snapshot(img):
    if img is None:
        return None, "Take a photo first.", gr.update(), 25, 15, 75, 90, None
    dets = detector.predict(img)
    h, w = img.shape[:2]
    if dets:
        d = dets[0]
        x1, y1, x2, y2 = d.box
        guess = {"class": d.cls, "conf": round(d.conf, 3), "box_norm_xyxy": [x1 / w, y1 / h, x2 / w, y2 / h]}
        msg = (f"The model thinks you look **{d.cls}** ({d.conf:.0%}). If that is wrong, or the box "
               "does not fit your face, fix it below.")
        vals = [x1 / w * 100, y1 / h * 100, x2 / w * 100, y2 / h * 100]
        cls = d.cls
    else:
        guess = None
        msg = "The model did not find a face. Pick the right class and drag the sliders so the box covers your face."
        vals, cls = [25, 15, 75, 90], "awake"
    return (preview(img, cls, *vals), msg, gr.update(value=cls), *[round(float(v), 1) for v in vals], guess)


def on_submit(img, cls, l, t, r, b, consent, guess, count):
    count = count or 0
    if img is None:
        return "Take a photo first.", count
    if not consent:
        return "Please tick the consent box first. Nothing was saved.", count
    if count >= MAX_SUBMISSIONS_PER_SESSION:
        return f"Thanks! You've sent {count} photos already, which is the limit for one visit.", count
    if store.counts()["pending"] >= MAX_PENDING:
        return "The review queue is full right now. Please try again in a few days.", count
    x1, y1, x2, y2 = pct_box_to_px(img, l, t, r, b)
    h, w = img.shape[:2]
    if (x2 - x1) < 0.05 * w or (y2 - y1) < 0.05 * h:
        return "The box is too small. Make it cover your face.", count
    sid, code = store.submit(to_jpeg(img), cls, (x1 / w, y1 / h, x2 / w, y2 / h), guess,
                             {"accepted": True, "text_version": "v1", "at": time.time()})
    return (f"✅ Sent for review. Thank you!\n\n**Save these to delete your photo later:**\n\n"
            f"Submission ID: `{sid}`\n\nDelete code: `{code}`\n\n"
            "This code is shown only once and we cannot recover it."), count + 1


# ---------------------------------------------------------------- tab 3: delete
def on_delete(sid, code):
    if store.delete_by_code(sid or "", code or ""):
        return "🗑️ Deleted. Your photo and its label are gone from the review queue and training data."
    time.sleep(1.0)
    return "No submission matched that ID and code."


# ---------------------------------------------------------------- tab 4: review
def admin_load(pw):
    if not check_password(pw):
        return [], 0, "Wrong password, or ADMIN_PASSWORD is not set.", None, gr.update(), 0, 0, 0, 0
    if hasattr(store, "refresh"):
        store.refresh()
    expired = store.expire_old_pending()
    queue = [m["id"] for m in store.pending()]
    note = f" ({expired} unreviewed photos older than the time limit were deleted.)" if expired else ""
    return (queue, 0, *_admin_show(queue, 0, note))


def _admin_show(queue, i, note=""):
    c = store.counts()
    head = f"**{c['pending']} waiting, {c['approved']} approved so far.**{note}"
    if not queue or i >= len(queue):
        return head + "\n\nQueue is empty. 🎉", None, gr.update(value="awake"), 0, 0, 0, 0
    sid = queue[i]
    meta = next((m for m in store.pending() if m["id"] == sid), None)
    if meta is None:
        return head + f"\n\n{sid} is gone (the visitor may have deleted it).", None, gr.update(), 0, 0, 0, 0
    img = decode_jpeg(store.pending_image(sid))
    g = meta.get("model_guess")
    guess = f"model said {g['class']} ({g['conf']:.0%})" if g else "model found no face"
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(meta["submitted_at"]))
    l, t, r, b = [round(float(v) * 100, 1) for v in meta["box_norm_xyxy"]]
    info = f"{head}\n\nPhoto {i + 1} of {len(queue)} · `{sid}` · sent {when} · visitor says **{meta['class']}**, {guess}."
    return info, preview(img, meta["class"], l, t, r, b), gr.update(value=meta["class"]), l, t, r, b


def admin_preview(queue, i, cls, l, t, r, b):
    if not queue or i >= len(queue):
        return None
    try:
        img = decode_jpeg(store.pending_image(queue[i]))
    except Exception:
        return None
    return preview(img, cls, l, t, r, b)


def admin_act(action, pw, queue, i, cls, l, t, r, b):
    if not check_password(pw):
        return queue, i, "Wrong password.", None, gr.update(), 0, 0, 0, 0
    if queue and i < len(queue):
        sid = queue[i]
        try:
            if action == "approve":
                ls, rs = sorted((l, r))
                ts, bs = sorted((t, b))
                store.approve(sid, cls, (ls / 100, ts / 100, rs / 100, bs / 100))
            elif action == "reject":
                store.reject(sid)
        except FileNotFoundError:
            pass  # visitor deleted it in the meantime
        queue = queue[:i] + queue[i + 1:] if action in ("approve", "reject") else queue
        if action == "skip":
            i += 1
    return (queue, i, *_admin_show(queue, i))


# ---------------------------------------------------------------- layout
CSS = """
.alert{background:#d32f2f;color:#fff;font-size:1.6rem;font-weight:700;padding:16px;border-radius:10px;
       text-align:center;animation:pulse 0.8s infinite alternate}
@keyframes pulse{from{opacity:1}to{opacity:.55}}
.ok{font-size:1.3rem;padding:10px;text-align:center}
.none{opacity:.75;padding:10px;text-align:center}
"""

with gr.Blocks(title="Driver drowsiness detector") as demo:
    gr.Markdown(
        "# 😴 Driver drowsiness detector (owner tool)\n"
        "Use tab 4 to review corrections sent from the public web page. Tabs 1-3 are a local copy of the demo.\n\n"
        "A YOLOv5 model that looks at your face and says **awake** or **drowsy**, and raises a pull-over alert "
        f"when you look drowsy for {ALERT_SECONDS:g} seconds. It was trained on only 80 photos of one person, so it "
        "will often be wrong about you. That is the point of tab 2: you can correct it, and after a human review "
        "your photo helps the next version learn.\n\n"
        "**Privacy:** the live demo processes frames in memory and never saves them. Nothing is stored unless you "
        "choose to submit a photo in tab 2. This is a portfolio demo, not a safety device. Never use it while driving.")

    with gr.Tab("1 · Live demo"):
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Your webcam")
            out = gr.Image(label="What the model sees")
        status = gr.HTML()
        live_state = gr.State()
        cam.stream(live_step, [cam, live_state], [out, status, live_state],
                   stream_every=0.3, time_limit=120, concurrency_limit=4)
        gr.Markdown("Tip: close your eyes and let your head drop a little to see the alert. "
                    "Each session runs up to 2 minutes, then press record again.")

    with gr.Tab("2 · Help improve it"):
        gr.Markdown("Got a wrong answer? Take a photo, fix the label, and send it for review. "
                    "Only the project owner sees it, and only approved photos are used for training.")
        guess_state = gr.State()
        count_state = gr.State(0)
        with gr.Row():
            snap = gr.Image(sources=["webcam"], type="numpy", label="1. Take a photo")
            fixed = gr.Image(label="2. Check the box and label", interactive=False)
        verdict = gr.Markdown()
        cls_in = gr.Radio(CLASSES, value="awake", label="What is the right answer?")
        with gr.Row():
            sl = gr.Slider(0, 100, 25, step=0.5, label="Box left %")
            st = gr.Slider(0, 100, 15, step=0.5, label="Box top %")
            sr = gr.Slider(0, 100, 75, step=0.5, label="Box right %")
            sb = gr.Slider(0, 100, 90, step=0.5, label="Box bottom %")
        with gr.Accordion("Read before submitting: how your photo is used", open=False):
            gr.Markdown(CONSENT_TEXT)
        consent = gr.Checkbox(label="I am 18 or older, this is my own face, and I agree to the terms above. "
                                    "(Optional. Leave unticked and nothing is saved.)", value=False)
        send = gr.Button("Send for review", variant="primary")
        receipt = gr.Markdown()

        snap.change(on_snapshot, snap, [fixed, verdict, cls_in, sl, st, sr, sb, guess_state])
        for c in (cls_in, sl, st, sr, sb):
            c.change(preview, [snap, cls_in, sl, st, sr, sb], fixed, show_progress="hidden")
        send.click(on_submit, [snap, cls_in, sl, st, sr, sb, consent, guess_state, count_state],
                   [receipt, count_state])

    with gr.Tab("3 · Delete my photo"):
        gr.Markdown("Enter the ID and code you got after submitting. This removes your photo whether it is "
                    "still waiting for review or already approved.")
        d_id = gr.Textbox(label="Submission ID")
        d_code = gr.Textbox(label="Delete code", type="password")
        d_btn = gr.Button("Delete my photo", variant="stop")
        d_out = gr.Markdown()
        d_btn.click(on_delete, [d_id, d_code], d_out)

    with gr.Tab("4 · Review (owner only)"):
        pw = gr.Textbox(label="Owner password", type="password")
        load = gr.Button("Open review queue")
        q_state, i_state = gr.State([]), gr.State(0)
        a_info = gr.Markdown()
        a_img = gr.Image(label="Submission", interactive=False)
        a_cls = gr.Radio(CLASSES, label="Class (change it if the visitor got it wrong)")
        with gr.Row():
            al = gr.Slider(0, 100, step=0.5, label="Left %")
            at = gr.Slider(0, 100, step=0.5, label="Top %")
            ar = gr.Slider(0, 100, step=0.5, label="Right %")
            ab = gr.Slider(0, 100, step=0.5, label="Bottom %")
        with gr.Row():
            b_ok = gr.Button("✅ Approve (add to training data)", variant="primary")
            b_no = gr.Button("❌ Reject (delete photo)", variant="stop")
            b_skip = gr.Button("Skip for now")
        outs = [q_state, i_state, a_info, a_img, a_cls, al, at, ar, ab]
        load.click(admin_load, pw, outs)
        for btn, act in ((b_ok, "approve"), (b_no, "reject"), (b_skip, "skip")):
            btn.click(lambda *a, act=act: admin_act(act, *a), [pw, q_state, i_state, a_cls, al, at, ar, ab], outs)
        for c in (a_cls, al, at, ar, ab):
            c.input(admin_preview, [q_state, i_state, a_cls, al, at, ar, ab], a_img, show_progress="hidden")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(css=CSS, server_name=os.environ.get("HOST", "127.0.0.1"))
