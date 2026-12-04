"""DeepShield on Streamlit Community Cloud (free hosting, no card needed).

The real DeepShield page (app/static) runs inside a Streamlit component, and live/bridge.js
sends its API calls to this file, which runs the same pipeline as the FastAPI app.

Deploy: share.streamlit.io, Create app, this repository, branch main, main file
live/streamlit_app.py, Python 3.12. See docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

RAW = "https://media.githubusercontent.com/media/MoamenFouad/deep-fake-ai-powered-detector/main/"
STATIC = ROOT / "app" / "static"


def ensure_real_file(path: Path) -> None:
    """Files stored in Git LFS can arrive as small pointer files; fetch the real bytes then."""
    if path.exists() and not path.read_bytes()[:40].startswith(b"version https://git-lfs"):
        return
    rel = path.relative_to(ROOT).as_posix()
    with urllib.request.urlopen(RAW + rel, timeout=60) as r:
        path.write_bytes(r.read())


@st.cache_resource(show_spinner=False)
def build_ui() -> str:
    """Copy the real page into a folder the component serves, with relative paths and the bridge."""
    for p in [*(ROOT / "models").glob("*.npz"), *(STATIC / "samples").glob("*.jpg"), *(STATIC / "fonts").glob("*.woff2")]:
        ensure_real_file(p)
    out = Path(tempfile.mkdtemp(prefix="deepshield-ui-"))
    shutil.copytree(STATIC, out, dirs_exist_ok=True)
    html = (STATIC / "index.html").read_text()
    html = html.replace('"/static/', '"./').replace('href="/docs"',
                                                    'href="https://github.com/MoamenFouad/deep-fake-ai-powered-detector#-api-reference" target="_blank"')
    html = html.replace('<script src="./app.js"></script>',
                        '<script src="./bridge.js"></script>\n  <script src="./app.js"></script>')
    # Inside a frame that grows with the page, viewport units would grow with it.
    html = html.replace("</head>", "<style>@media (min-width:1101px){.app{height:820px!important}}"
                                   "html,body{overflow:hidden}a[href^='https://github.com']{cursor:pointer}</style>\n</head>")
    (out / "index.html").write_text(html)
    shutil.copy(Path(__file__).with_name("bridge.js"), out / "bridge.js")
    return str(out)


@st.cache_resource(show_spinner=False)
def analyzer():
    from app.api.deps import get_analyzer
    return get_analyzer()


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    out = json.loads((ROOT / "reports" / "metrics.json").read_text())
    wild = ROOT / "reports" / "wild_metrics.json"
    if wild.exists():
        out["wild"] = json.loads(wild.read_text())
    return out


st.set_page_config(page_title="DeepShield, deepfake detector", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer { display:none !important; }
.block-container, [data-testid="stMainBlockContainer"] { padding:0 !important; max-width:100% !important; }
[data-testid="stAppViewContainer"], .stApp { background:#f4f3ef; }
iframe { display:block; border:0; width:100%; }
</style>""", unsafe_allow_html=True)

ui = components.declare_component("deepshield", path=build_ui())
state = st.session_state
state.setdefault("responses", {})
state.setdefault("results", {})

request = ui(metrics=metrics(), responses=state.responses, key="deepshield", default=None)

if request and request.get("nonce") not in state.responses:
    nonce, kind = request["nonce"], request.get("kind")
    reply: dict
    if kind == "analyze":
        data = base64.b64decode(request.get("b64", ""))
        name = request.get("name") or "upload"
        video = (request.get("type") or "").startswith("video") or name.lower().rsplit(".", 1)[-1] in {
            "mp4", "mov", "webm", "avi", "mkv"}
        limit = (60 if video else 10) * 1024 * 1024
        try:
            if len(data) > limit:
                raise ValueError(f"File too large. Maximum is {limit // (1024 * 1024)} MB.")
            eng = analyzer()
            result = eng.analyze_video(data, name) if video else eng.analyze_image(data, name)
            state.results = {**dict(list(state.results.items())[-7:]), result.id: result}
            reply = {"status": 200, "body": result.model_dump(mode="json")}
        except Exception as exc:  # invalid media, too large, and so on
            reply = {"status": 422, "body": {"detail": str(exc) or "This file could not be checked."}}
    elif kind == "report":
        from app.services.report import build_pdf

        result = state.results.get(request.get("id"))
        reply = {"status": 200, "body": {"pdf": base64.b64encode(build_pdf(result)).decode()} if result else {}}
    else:
        reply = {"status": 400, "body": {"detail": "Unknown request."}}
    # Keep only the latest replies so the page's arguments stay small.
    state.responses = {**dict(list(state.responses.items())[-2:]), nonce: reply}
    st.rerun()
