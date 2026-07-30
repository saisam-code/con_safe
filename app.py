"""
app.py
Streamlit dashboard for AI Construction Site Safety Monitor.

Run with:
    streamlit run app.py

Lets you:
  - Upload a demo construction video (or use webcam)
  - See live annotated feed (PPE violations + zone intrusion)
  - See a running violation counter + live log table
  - Download the violation report as CSV
"""

import streamlit as st
import cv2
import tempfile
import time
import pandas as pd

from detector import SafetyMonitor, MODEL_PATH

st.set_page_config(page_title="AI Construction Site Safety Monitor", layout="wide")

st.title("🦺 AI Construction Site Safety Monitor")
st.caption("Real-time PPE compliance & restricted-zone detection using YOLOv8 + OpenCV")

# --- Sidebar controls ---------------------------------------------------
st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model weights path", value=MODEL_PATH)
source_type = st.sidebar.radio("Video source", ["Upload video", "Webcam"])

uploaded_file = None
if source_type == "Upload video":
    uploaded_file = st.sidebar.file_uploader("Upload demo video", type=["mp4", "mov", "avi"])

start_btn = st.sidebar.button("▶ Start Monitoring")

# --- Main layout ----------------------------------------------------------
col_video, col_stats = st.columns([2, 1])

with col_video:
    video_placeholder = st.empty()

with col_stats:
    st.subheader("Live Violation Count")
    count_placeholder = st.empty()
    st.subheader("Violation Log")
    log_placeholder = st.empty()

# --- Run monitoring ---------------------------------------------------------
if start_btn:
    try:
        monitor = SafetyMonitor(model_path)
    except Exception as e:
        st.error(f"Could not load model at '{model_path}'. Error: {e}")
        st.stop()

    # Resolve video source
    if source_type == "Webcam":
        cap_source = 0
    else:
        if uploaded_file is None:
            st.warning("Please upload a video file first.")
            st.stop()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        cap_source = tfile.name

    cap = cv2.VideoCapture(cap_source)
    frame_no = 0

    if not cap.isOpened():
        st.error("Could not open video source.")
        st.stop()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1

        annotated = monitor.process_frame(frame, frame_no)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        video_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

        df = monitor.get_log()
        count_placeholder.metric("Total Violations", len(df))
        if not df.empty:
            log_placeholder.dataframe(df.tail(10), use_container_width=True)

        time.sleep(0.01)  # small delay so UI can refresh smoothly

    cap.release()

    # Final report + download button
    if not monitor.get_log().empty:
        report_path = monitor.export_report()
        with open(report_path, "rb") as f:
            st.sidebar.download_button(
                "⬇ Download Violation Report (CSV)",
                data=f,
                file_name="violation_report.csv",
                mime="text/csv",
            )
    st.success(f"Processing complete. {len(monitor.violations)} violations logged.")

else:
    st.info("Configure your video source in the sidebar, then click **Start Monitoring**.")
