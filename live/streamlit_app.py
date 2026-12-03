"""DeepShield on Streamlit Community Cloud (free hosting, no card needed).

The same pipeline as the FastAPI app (app/services), with a Streamlit page around it.
Deploy: share.streamlit.io, New app, this repository, branch main, main file
live/streamlit_app.py, Python 3.12. See docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import base64
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import streamlit as st  # noqa: E402

RAW = "https://media.githubusercontent.com/media/MoamenFouad/deep-fake-ai-powered-detector/main/"


def ensure_real_file(rel: str) -> Path:
    """Files stored in Git LFS may arrive as small pointer files; fetch the real bytes then."""
    path = ROOT / rel
    if not path.exists() or path.read_bytes()[:40].startswith(b"version https://git-lfs"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RAW + rel, timeout=60) as r:
            path.write_bytes(r.read())
    return path


for rel in ("models/fusion_head.npz", "models/video_head.npz", "models/whole_head.npz", "models/similar_index.npz"):
    ensure_real_file(rel)

st.set_page_config(page_title="DeepShield, deepfake detector", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 1200px; }
.pill { display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; font-size:14px; }
.fake { background:#fbe3e0; color:#b3261e; } .real { background:#dff3e7; color:#157f4b; } .uncertain { background:#fbefd5; color:#8a5a00; }
.headline { font-size:30px; font-weight:800; line-height:1.15; margin:8px 0 4px; }
.muted { color:#6f6e69; font-size:15px; }
.meter { height:12px; border-radius:6px; background:#ecebe6; overflow:hidden; margin:10px 0 4px; }
.meter i { display:block; height:100%; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the two detectors (about a minute the first time)...")
def analyzer():
    from app.api.deps import get_analyzer
    return get_analyzer()


LABEL = {"fake": "Likely manipulated", "real": "Likely authentic", "uncertain": "Inconclusive"}
COLOR = {"fake": "#d33a2c", "real": "#157f4b", "uncertain": "#a86b06"}
SAMPLES = [("sample-1.jpg", "fake", "Generated with FLUX.1"), ("sample-2.jpg", "real", "Stock photo from Pexels"),
           ("sample-3.jpg", "real", "Stock photo from Pexels"), ("sample-4.jpg", "fake", "Generated with Midjourney"),
           ("sample-5.jpg", "real", "Stock photo from Pexels"), ("sample-6.jpg", "fake", "Generated with Stable Diffusion XL")]


def headline(r) -> str:
    if "provenance_ai" in r.notes:
        return "This image says it was " + ("edited" if r.provenance and r.provenance.kind == "edited" else "made") + " with AI."
    if "no_face" in r.notes:
        return f"We couldn't find a face in this {'video' if r.media_type == 'video' else 'image'}."
    if "unfamiliar" in r.notes:
        return "This photo is unlike anything we trained on."
    if r.verdict == "fake":
        if r.media_type == "video":
            return "This video most likely contains a manipulated face."
        face = max((f.fake_probability for f in r.faces), default=0)
        return "This face is most likely AI-generated or manipulated." if face >= 0.5 else "This picture is most likely AI-generated."
    if r.verdict == "real":
        return "The face in this video looks authentic." if r.media_type == "video" else "This face looks authentic."
    return "This one is too close to call."


def show(r, data: bytes, name: str, truth=None):
    left, right = st.columns([1, 1.15], gap="large")
    decisive = max(r.faces, key=lambda f: f.fake_probability) if r.faces else None
    with left:
        if r.media_type == "image":
            st.image(data, caption=name, width="stretch")
        else:
            st.video(data)
        if decisive and decisive.crop_png and decisive.heatmap_png and "no_face" not in r.notes:
            a, b = st.columns(2)
            a.image(base64.b64decode(decisive.crop_png), caption="Face", width="stretch")
            b.image(base64.b64decode(decisive.heatmap_png),
                    caption=f"Evidence map: warm areas pushed toward {'authentic' if decisive.explains == 'real' else 'manipulated'}",
                    width="stretch")
    with right:
        kind = "fake" if "provenance_ai" in r.notes else r.verdict
        label = "Labeled as AI" if "provenance_ai" in r.notes else ("No face found" if "no_face" in r.notes else LABEL[kind])
        p = r.fake_probability
        st.markdown(f"<span class='pill {kind}'>{label}</span><div class='headline'>{headline(r)}</div>"
                    f"<div class='meter'><i style='width:{max(p * 100, 1.5):.1f}%;background:{COLOR[kind]}'></i></div>"
                    f"<div class='muted'>{p:.1%} manipulation probability · {r.confidence:.0%} confidence · "
                    f"{r.processing_ms / 1000:.1f} s</div>", unsafe_allow_html=True)
        if truth:
            right_answer = r.verdict == truth[0]
            st.info(f"Answer: this sample is {'AI-generated' if truth[0] == 'fake' else 'a real photo'} ({truth[1]}). "
                    + ("DeepShield got it right." if right_answer else "DeepShield was not sure." if r.verdict == "uncertain"
                       else "DeepShield got this one wrong."))
        if r.media_type == "image" and r.whole_image_probability is not None and r.faces and "no_face" not in r.notes:
            st.subheader("Two views")
            a, b = st.columns(2)
            a.metric("The face", f"{max(f.fake_probability for f in r.faces):.1%}")
            b.metric("The whole picture", f"{r.whole_image_probability:.1%}")
            st.caption("The score at the top combines both views.")
        if r.media_type == "video" and r.timeline:
            st.subheader("Timeline")
            st.line_chart({"fake probability": [t.fake_probability if t.fake_probability is not None else float("nan")
                                                for t in r.timeline]}, height=180)
        if decisive and decisive.model_scores and "no_face" not in r.notes:
            st.subheader("Detector agreement")
            cols = st.columns(len(decisive.model_scores))
            for c, (k, v) in zip(cols, decisive.model_scores.items()):
                c.metric(k, f"{v:.1%}")
        if decisive and decisive.similar and "no_face" not in r.notes:
            st.subheader("Closest known cases")
            fakes = sum(s.label == "fake" for s in decisive.similar)
            st.write(f"{fakes} of the {len(decisive.similar)} most similar training faces are fakes.")
            st.table([{"Known case": s.kind, "Label": s.label, "Similarity": round(s.similarity, 2)} for s in decisive.similar])
        if r.media_type == "image":
            st.subheader("What the file says")
            pv = r.provenance
            if pv and pv.ai:
                st.write(f"Its {pv.source.upper()} metadata says it was {'edited' if pv.kind == 'edited' else 'made'} with AI"
                         + (f" ({pv.tool})." if pv.tool else "."))
            elif pv and pv.source == "c2pa":
                st.write(f"It carries Content Credentials{' signed by ' + pv.tool if pv.tool else ''} with no AI step recorded.")
            else:
                st.write("No Content Credentials or AI label found. That is normal: screenshots, WhatsApp and most social "
                         "apps remove them, so their absence proves nothing.")
            if pv and pv.camera:
                st.caption(f"The EXIF data names a camera: {pv.camera}. Easy to edit, so it is a hint, not proof.")
        from app.services.report import build_pdf
        st.download_button("Download PDF report", build_pdf(r), file_name="deepshield-report.pdf", mime="application/pdf")


st.title("🛡️ DeepShield")
st.markdown("#### Is this face real? See why.")
st.markdown("<div class='muted'>Drop a photo or a short video. DeepShield reads what the file says about itself, "
            "checks every face and the whole picture with two AI detectors, and shows the evidence. "
            "Files are checked in memory and never stored.</div>", unsafe_allow_html=True)

eng = analyzer()
tab_check, tab_samples, tab_about = st.tabs(["Check a file", "Try a sample", "How it works"])

with tab_check:
    up = st.file_uploader("Photo (JPG, PNG, WEBP up to 10 MB) or video (MP4, MOV, WEBM up to 60 MB)",
                          type=["jpg", "jpeg", "png", "webp", "bmp", "mp4", "mov", "webm", "avi", "mkv"])
    if up is not None:
        data = up.getvalue()
        video = up.type.startswith("video") or up.name.lower().rsplit(".", 1)[-1] in {"mp4", "mov", "webm", "avi", "mkv"}
        if len(data) > (60 if video else 10) * 1024 * 1024:
            st.error(f"The file is too large. The limit is {60 if video else 10} MB.")
        else:
            with st.spinner("Checking the video (15 to 30 seconds)..." if video else "Checking your photo..."):
                try:
                    r = eng.analyze_video(data, up.name) if video else eng.analyze_image(data, up.name)
                except Exception as exc:  # invalid media and friends
                    st.error(str(exc))
                    r = None
            if r is not None:
                show(r, data, up.name)

with tab_samples:
    st.write("Three of these are real photos and three are AI. Pick one and see.")
    cols = st.columns(6)
    pick = None
    for i, (f, truth, origin) in enumerate(SAMPLES):
        path = ensure_real_file(f"app/static/samples/{f}")
        cols[i].image(str(path), width="stretch")
        if cols[i].button(f"Check {i + 1}", key=f"s{i}", width="stretch"):
            pick = (path, truth, origin)
    if pick:
        data = pick[0].read_bytes()
        with st.spinner("Checking..."):
            r = eng.analyze_image(data, pick[0].name)
        show(r, data, pick[0].name, truth=(pick[1], pick[2]))

with tab_about:
    st.markdown("""
1. **Read the label.** ChatGPT, Gemini and Adobe sign their images with C2PA Content Credentials, and Midjourney writes
   an IPTC label. If the file says AI made it, that decides the verdict.
2. **Two detectors look twice.** A ViT (Community Forensics, CVPR 2025) and a SigLIP deepfake detector read every face
   and the whole picture. Small layers we trained combine them into one calibrated probability.
3. **Show the evidence.** Grad-CAM evidence map, detector agreement, the closest of 13,751 labeled training faces, and
   a PDF report.

**Measured on 1,995 real-world images it never saw:** real photos wrongly called fake fell from 7.9% to 1.3%, AI images
caught rose from 56% to 87%, AUC 0.987.

A probability, not proof. Weakest on distilled generators such as Flux.2 klein, high-quality face swaps and talking-head
avatars. Source code, model card and documentation:
[github.com/MoamenFouad/deep-fake-ai-powered-detector](https://github.com/MoamenFouad/deep-fake-ai-powered-detector).
""")

st.caption("Built by Moamen Ahmed Fouad for the DEPI Machine Learning track, 2026.")
