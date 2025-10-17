import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tempfile
import streamlit as st
from modules.base.manager import DecoderManager

IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
ALL_TYPES = IMAGE_TYPES + VIDEO_TYPES

@st.cache_resource
def get_manager():
    return DecoderManager()

st.set_page_config(page_title="Watermark Detection Demo", layout="centered")
st.title("Watermark Detection Demo")
st.caption("Upload an image or video and run all compatible decoders in parallel.")

uploaded = st.file_uploader("Upload media", type=ALL_TYPES)
max_workers = st.number_input("Max workers (threads)", min_value=1, value=4, step=1)

if uploaded:
    suffix = "." + uploaded.name.split(".")[-1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    if suffix.lstrip(".") in IMAGE_TYPES:
        st.image(tmp_path, caption=uploaded.name, use_container_width=True)
    else:
        with open(tmp_path, "rb") as f:
            st.video(f.read())

    if st.button("Run detection"):
        mgr = get_manager()
        with st.spinner("Running detectors..."):
            results = mgr.detect(tmp_path, max_workers=int(max_workers))

        if not results:
            st.warning("No results returned.")
        else:
            rows = []
            for name, res in results.items():
                detected = res.get("message", "") == "Watermark detected"
                msg = res.get("message", "")
                rows.append((name, detected, msg))
            rows.sort(key=lambda r: (not r[1], r[0].lower()))

            st.subheader(f"Results ({sum(1 for _, d, _ in rows if d)} detected)")
            for name, detected, msg in rows:
                (st.success if detected else st.info)(f"{name}: {msg}")
else:
    st.info("Upload an image or video to begin.")