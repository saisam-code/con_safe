"""
app.py
Interactive Streamlit dashboard for AI Construction Site Safety Monitor.
FULLY OFFLINE — local best.pt model, no API key needed.

Run with:
    streamlit run app.py

Features:
  - Upload video OR use live webcam
  - Live annotated detection feed (boxes + labels + confidence)
  - Adjustable confidence threshold (live, no restart needed)
  - Adjustable restricted zone (rectangle, set as % of frame so it works
    on any video resolution) with on/off toggle
  - Live metrics: total violations, violations by type, FPS
  - Live bar chart of violation types
  - Violation log table + CSV export
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import time

from detector import SafetyMonitor, MODEL_PATH, DEFAULT_CONFIDENCE

st.set_page_config(page_title="AI Construction Site Safety Monitor", layout="wide")


@st.cache_resource(show_spinner="Loading model (first run only)...")
def load_monitor(model_path: str):
    """Cached so the YOLO model is loaded from disk ONCE, not on every
    slider tweak / Streamlit rerun. This is the single biggest speed win.
    Cached only on model_path — confidence is set afterward so tweaking
    the slider doesn't reload the model."""
    return SafetyMonitor(model_path, confidence=DEFAULT_CONFIDENCE)



# ---------------------------------------------------------------------------
# Minimal custom styling for a more "dashboard" feel
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: rgba(28, 131, 225, 0.08);
        border: 1px solid rgba(28, 131, 225, 0.25);
        border-radius: 10px;
        padding: 12px;
    }
    .live-badge {
        display: inline-block;
        background-color: #ff4b4b;
        color: white;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

st.title("🦺 AI Construction Site Safety Monitor")
st.caption("Real-time PPE compliance & restricted-zone detection — fully offline (local YOLOv8 model)")

# ---------------------------------------------------------------------------
# Sidebar — all the interactive controls
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Settings")

model_path = st.sidebar.text_input("Model weights path (best.pt)", value=MODEL_PATH)

confidence = st.sidebar.slider(
    "Detection confidence threshold", min_value=0.1, max_value=0.9,
    value=DEFAULT_CONFIDENCE, step=0.05,
    help="Lower = catches more objects but more false positives"
)

frame_skip = st.sidebar.slider(
    "Process every Nth frame", min_value=1, max_value=5, value=2,
    help="Higher = faster but choppier. 2-3 is usually a good balance on CPU."
)

st.sidebar.divider()
st.sidebar.subheader("🚧 Restricted Zone")
zone_enabled = st.sidebar.checkbox("Enable restricted zone detection", value=True)

if zone_enabled:
    st.sidebar.caption("Define zone as % of frame (works on any video size)")
    zx1 = st.sidebar.slider("Left edge (%)", 0, 100, 60)
    zy1 = st.sidebar.slider("Top edge (%)", 0, 100, 10)
    zx2 = st.sidebar.slider("Right edge (%)", 0, 100, 100)
    zy2 = st.sidebar.slider("Bottom edge (%)", 0, 100, 100)

st.sidebar.divider()
source_type = st.sidebar.radio("📹 Video source", ["Upload video", "Webcam (live)"])

uploaded_file = None
if source_type == "Upload video":
    uploaded_file = st.sidebar.file_uploader("Upload demo video", type=["mp4", "mov", "avi"])

start_btn = st.sidebar.button("▶ Start Monitoring", type="primary", use_container_width=True)
stop_btn = st.sidebar.button("⏹ Stop", use_container_width=True)

if "running" not in st.session_state:
    st.session_state.running = False
if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

# ---------------------------------------------------------------------------
# Main layout — tabs for Live view vs Analytics
# ---------------------------------------------------------------------------
tab_live, tab_analytics = st.tabs(["🎥 Live Monitor", "📊 Analytics"])

with tab_live:
    top_row = st.columns([3, 1])
    with top_row[0]:
        video_placeholder = st.empty()
    with top_row[1]:
        live_badge_placeholder = st.empty()
        fps_placeholder = st.empty()
        m1 = st.empty()
        m2 = st.empty()
        m3 = st.empty()

with tab_analytics:
    st.subheader("Violation breakdown")
    chart_placeholder = st.empty()
    st.subheader("Full violation log")
    log_placeholder = st.empty()
    download_placeholder = st.empty()

# ---------------------------------------------------------------------------
# Monitoring loop
# ---------------------------------------------------------------------------
if st.session_state.running:
    try:
        monitor = load_monitor(model_path)
        monitor.confidence = confidence  # update live without reloading model
        monitor.violations = []  # fresh log for this run
    except Exception as e:
        st.error(f"Could not load model at '{model_path}'. Make sure best.pt "
                 f"is in this folder (or update the path in the sidebar). Error: {e}")
        st.stop()

    if source_type == "Webcam (live)":
        cap_source = 0
    else:
        if uploaded_file is None:
            st.warning("Please upload a video file first.")
            st.stop()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        cap_source = tfile.name

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        st.error("Could not open video source. If using webcam, check camera permissions.")
        st.stop()

    # Set the pixel zone now that we know frame dimensions
    ret0, frame0 = cap.read()
    if not ret0:
        st.error("Could not read from video source.")
        st.stop()
    h, w = frame0.shape[:2]
    # Note: we already consumed frame 0 above to read its dimensions.
    # We do NOT seek back to frame 0 — cv2's CAP_PROP_POS_FRAMES seek is
    # unreliable across video codecs and can return bad/empty frames.
    # Losing one frame at the very start is harmless.

    if zone_enabled:
        zone = np.array([
            [int(w * zx1 / 100), int(h * zy1 / 100)],
            [int(w * zx2 / 100), int(h * zy1 / 100)],
            [int(w * zx2 / 100), int(h * zy2 / 100)],
            [int(w * zx1 / 100), int(h * zy2 / 100)],
        ], dtype=np.int32)
        monitor.restricted_zone = zone

    frame_no = 0
    prev_time = time.time()
    last_annotated_rgb = None

    live_badge_placeholder.markdown('<span class="live-badge">● LIVE</span>', unsafe_allow_html=True)

    while cap.isOpened() and st.session_state.running:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            break
        frame_no += 1

        if frame_no % frame_skip == 0 or last_annotated_rgb is None:
            try:
                annotated = monitor.process_frame(frame, frame_no)
                if annotated is None:
                    continue
                # Ensure 3-channel uint8 BGR before converting, in case the
                # source video has an unusual format (grayscale, alpha, etc.)
                if len(annotated.shape) == 2:
                    annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
                elif annotated.shape[2] == 4:
                    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGRA2BGR)
                annotated = annotated.astype("uint8")
                last_annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            except Exception as frame_err:
                st.warning(f"Skipped a bad frame: {frame_err}")
                continue

        if last_annotated_rgb is not None:
            video_placeholder.image(last_annotated_rgb, channels="RGB", use_container_width=True)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps_placeholder.caption(f"⚡ {fps:.1f} FPS")

        df = monitor.get_log()
        total = len(df)
        ppe_count = int((df["violation_type"].isin(
            ["NO-Hardhat", "NO-Safety Vest"])).sum()) if not df.empty else 0
        zone_count = int((df["violation_type"] == "unauthorized-zone-entry").sum()) if not df.empty else 0

        m1.metric("Total Violations", total)
        m2.metric("PPE Violations", ppe_count)
        m3.metric("Zone Intrusions", zone_count)

        if not df.empty:
            counts = df["violation_type"].value_counts()
            chart_placeholder.bar_chart(counts)
            log_placeholder.dataframe(df.tail(20), use_container_width=True, height=300)

        # Re-check the stop button each loop without blocking
        time.sleep(0.01)

    cap.release()
    live_badge_placeholder.empty()

    final_df = monitor.get_log()
    if not final_df.empty:
        report_path = monitor.export_report()
        with open(report_path, "rb") as f:
            download_placeholder.download_button(
                "⬇ Download Violation Report (CSV)",
                data=f,
                file_name="violation_report.csv",
                mime="text/csv",
            )
    st.success(f"Processing complete. {len(final_df)} violations logged.")
    st.session_state.running = False

else:
    with tab_live:
        video_placeholder.info(
            "Configure your settings in the sidebar (confidence, restricted zone, "
            "video source), then click **Start Monitoring**."
        )