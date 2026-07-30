import os
import time
import tempfile
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from detector import SafetyMonitor


# -------------------------------------------------
# PAGE CONFIG - MUST BE FIRST STREAMLIT COMMAND
# -------------------------------------------------

st.set_page_config(
    page_title="SiteSentinel AI",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(255, 145, 45, 0.10), transparent 28%),
        radial-gradient(circle at 85% 80%, rgba(255, 80, 50, 0.06), transparent 25%),
        #0b0e13;
    color: #f3f5f7;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #10151d;
    border-right: 1px solid #252d38;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff;
}

.hero {
    background: linear-gradient(
        135deg,
        rgba(24, 30, 39, 0.96),
        rgba(15, 19, 26, 0.96)
    );
    border: 1px solid #293340;
    border-radius: 20px;
    padding: 24px 28px;
    margin-bottom: 18px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.25);
}

.hero-title {
    font-size: 2.15rem;
    font-weight: 800;
    letter-spacing: -0.8px;
    color: #ffffff;
}

.hero-subtitle {
    color: #929dab;
    font-size: 1rem;
    margin-top: 4px;
}

.status-online {
    display: inline-block;
    color: #5be39b;
    background: rgba(48, 202, 124, 0.10);
    border: 1px solid rgba(48, 202, 124, 0.28);
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
}

.metric-card {
    background: linear-gradient(
        145deg,
        rgba(25, 31, 40, 0.98),
        rgba(17, 22, 29, 0.98)
    );
    border: 1px solid #2a3440;
    border-radius: 17px;
    padding: 18px 20px;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

.metric-label {
    color: #909baa;
    font-size: 0.82rem;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}

.metric-value {
    color: #ffffff;
    font-size: 2.15rem;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #6fe0a5;
    font-size: 0.78rem;
    margin-top: 3px;
}

.panel {
    background: rgba(18, 23, 31, 0.96);
    border: 1px solid #29333e;
    border-radius: 18px;
    padding: 18px;
}

.panel-title {
    color: #ffffff;
    font-size: 1.05rem;
    font-weight: 750;
    margin-bottom: 12px;
}

.alert-critical {
    background: rgba(255, 77, 77, 0.10);
    border-left: 4px solid #ff5757;
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 10px;
}

.alert-warning {
    background: rgba(255, 174, 66, 0.10);
    border-left: 4px solid #ffb347;
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 10px;
}

.alert-time {
    color: #7f8a98;
    font-size: 0.72rem;
}

.section-label {
    color: #ffffff;
    font-size: 1.15rem;
    font-weight: 750;
    margin: 10px 0 12px 0;
}

div[data-testid="stFileUploader"] {
    border: 1px dashed #46515e;
    border-radius: 12px;
    padding: 8px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# HELPERS
# -------------------------------------------------

MODEL_PATHS = [
    "best.pt",
    os.path.join("models", "best.pt"),
]


def find_model():
    for path in MODEL_PATHS:
        if os.path.exists(path):
            return path
    return None


def build_zone(width, height, enabled):
    if not enabled:
        return None

    return np.array([
        [int(width * 0.60), int(height * 0.15)],
        [int(width * 0.95), int(height * 0.15)],
        [int(width * 0.95), int(height * 0.85)],
        [int(width * 0.60), int(height * 0.85)],
    ], dtype=np.int32)


def make_gauge(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={
            "suffix": "%",
            "font": {"size": 40, "color": "#ffffff"}
        },
        title={
            "text": "Safety Compliance",
            "font": {"size": 18, "color": "#aeb7c2"}
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#8b95a1"
            },
            "bar": {"color": "#55d695"},
            "bgcolor": "#202833",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "#3a2024"},
                {"range": [50, 80], "color": "#3c3422"},
                {"range": [80, 100], "color": "#1e382e"},
            ],
        }
    ))

    fig.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        margin={"l": 25, "r": 25, "t": 55, "b": 10}
    )
    return fig


def count_current_detections(monitor, frame):
    """
    Runs a lightweight prediction for current frame statistics.
    The annotated frame is still produced by monitor.process_frame().
    """
    result = monitor.model(
        frame,
        conf=monitor.confidence,
        imgsz=monitor.imgsz,
        verbose=False
    )[0]

    people = 0
    violations = 0

    for box in result.boxes:
        class_id = int(box.cls[0])
        label = monitor.model.names.get(
            class_id,
            monitor.model.names[class_id]
            if isinstance(monitor.model.names, list)
            else str(class_id)
        )

        if label == "Person":
            people += 1

        if label in {"NO-Hardhat", "NO-Safety Vest"}:
            violations += 1

    return people, violations


def metric_card(column, label, value, note):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# -------------------------------------------------
# HEADER
# -------------------------------------------------

left_header, right_header = st.columns([5, 1])

with left_header:
    st.markdown("""
    <div class="hero">
        <div class="hero-title">🦺 SiteSentinel AI</div>
        <div class="hero-subtitle">
            Real-Time Construction Site Safety Monitoring
        </div>
    </div>
    """, unsafe_allow_html=True)

with right_header:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="status-online">● SYSTEM ONLINE</div>',
        unsafe_allow_html=True
    )
    st.caption(datetime.now().strftime("%d %b %Y · %I:%M %p"))


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("Control Center")

source_type = st.sidebar.radio(
    "Input Source",
    ["Upload Video", "Webcam"]
)

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05
)

imgsz = st.sidebar.select_slider(
    "Inference Resolution",
    options=[320, 384, 416, 512, 640],
    value=384
)

zone_enabled = st.sidebar.toggle(
    "Restricted Zone",
    value=True
)

st.sidebar.divider()

model_path = find_model()

if model_path:
    st.sidebar.success(f"Model loaded: {model_path}")
else:
    st.sidebar.error(
        "Model not found. Put best.pt in event/ "
        "or event/models/"
    )

uploaded_video = None

if source_type == "Upload Video":
    uploaded_video = st.sidebar.file_uploader(
        "Upload construction video",
        type=["mp4", "avi", "mov", "mkv"]
    )

start_button = st.sidebar.button(
    "Start Safety Monitoring",
    type="primary",
    disabled=(model_path is None)
)

stop_button = st.sidebar.button("Stop")


# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------

defaults = {
    "total_people": 0,
    "total_violations": 0,
    "frames_processed": 0,
    "fps": 0.0,
    "running": False,
    "monitor": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

if stop_button:
    st.session_state.running = False


# -------------------------------------------------
# KPI CARDS
# -------------------------------------------------

k1, k2, k3, k4 = st.columns(4)

metric_card(
    k1,
    "Workers Detected",
    str(st.session_state.total_people),
    "Current frame"
)

metric_card(
    k2,
    "PPE Violations",
    str(st.session_state.total_violations),
    "Logged incidents"
)

processed = st.session_state.frames_processed
violations = st.session_state.total_violations

if processed > 0:
    compliance = max(
        0.0,
        min(
            100.0,
            100.0 - (violations / max(processed, 1)) * 100
        )
    )
else:
    compliance = 100.0

metric_card(
    k3,
    "Compliance",
    f"{compliance:.1f}%",
    "Safety score"
)

metric_card(
    k4,
    "Processing FPS",
    f"{st.session_state.fps:.1f}",
    "Current speed"
)

st.markdown("<br>", unsafe_allow_html=True)


# -------------------------------------------------
# MAIN DASHBOARD
# -------------------------------------------------

video_column, alert_column = st.columns([2.5, 1])

with video_column:
    st.markdown(
        '<div class="section-label">Live Safety Monitoring</div>',
        unsafe_allow_html=True
    )
    video_placeholder = st.empty()
    status_placeholder = st.empty()

    if not start_button:
        video_placeholder.info(
            "Select an input source and click "
            "`Start Safety Monitoring`."
        )

with alert_column:
    st.markdown(
        '<div class="section-label">Live Alerts</div>',
        unsafe_allow_html=True
    )
    alerts_placeholder = st.empty()

    alerts_placeholder.markdown("""
    <div class="panel">
        <div style="color:#8f9aa7;">
            No active alerts. Monitoring is idle.
        </div>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------
# RUN DETECTION
# -------------------------------------------------

if start_button:

    if source_type == "Upload Video" and uploaded_video is None:
        st.error("Upload a video first.")
        st.stop()

    try:
        monitor = SafetyMonitor(
            model_path=model_path,
            confidence=confidence,
            restricted_zone=None,
            imgsz=imgsz
        )

        st.session_state.monitor = monitor
        st.session_state.running = True

    except Exception as error:
        st.error(f"Could not load the YOLO model: {error}")
        st.stop()

    temp_path = None

    if source_type == "Upload Video":

        suffix = os.path.splitext(uploaded_video.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:
            temp_file.write(uploaded_video.getbuffer())
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)

    else:
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Could not open the selected video source.")
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        st.stop()

    frame_number = 0
    last_time = time.time()

    while cap.isOpened() and st.session_state.running:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        height, width = frame.shape[:2]

        monitor.restricted_zone = build_zone(
            width,
            height,
            zone_enabled
        )

        frame_start = time.time()

        people, frame_violations = count_current_detections(
            monitor,
            frame.copy()
        )

        annotated_frame = monitor.process_frame(
            frame,
            frame_number
        )

        elapsed = max(
            time.time() - frame_start,
            0.0001
        )

        fps = 1.0 / elapsed

        st.session_state.total_people = people
        st.session_state.total_violations = len(
            monitor.violations
        )
        st.session_state.frames_processed = frame_number
        st.session_state.fps = fps

        rgb_frame = cv2.cvtColor(
            annotated_frame,
            cv2.COLOR_BGR2RGB
        )

        video_placeholder.image(
            rgb_frame,
            channels="RGB",
            use_column_width=True
        )

        status_placeholder.caption(
            f"Frame: {frame_number}  |  "
            f"FPS: {fps:.1f}  |  "
            f"People: {people}  |  "
            f"Current violations: {frame_violations}"
        )

        recent = monitor.get_log()

        if recent.empty:

            alerts_placeholder.markdown("""
            <div class="panel">
                <div style="color:#62db9b;font-weight:700;">
                    No violations detected
                </div>
                <div style="color:#8f9aa7;margin-top:5px;">
                    Site status is currently safe.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            latest = recent.tail(6).iloc[::-1]

            alert_html = '<div class="panel">'

            for _, row in latest.iterrows():

                violation = str(
                    row["violation_type"]
                )

                css_class = (
                    "alert-warning"
                    if violation == "unauthorized-zone-entry"
                    else "alert-critical"
                )

                display_name = violation.replace(
                    "-",
                    " "
                )

                alert_html += f"""
                <div class="{css_class}">
                    <b>{display_name}</b>
                    <div class="alert-time">
                        {row["timestamp"]}
                    </div>
                </div>
                """

            alert_html += "</div>"

            alerts_placeholder.markdown(
                alert_html,
                unsafe_allow_html=True
            )

        current_time = time.time()

        if current_time - last_time < 0.01:
            time.sleep(0.01)

        last_time = current_time

    cap.release()

    if temp_path and os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass

    st.session_state.running = False

    if frame_number > 0:
        st.success(
            f"Monitoring completed. "
            f"{len(monitor.violations)} violations logged."
        )


# -------------------------------------------------
# ANALYTICS
# -------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-label">Safety Analytics</div>',
    unsafe_allow_html=True
)

chart_column, report_column = st.columns([1, 1.4])

with chart_column:
    st.plotly_chart(
        make_gauge(compliance),
        use_container_width=True,
        config={"displayModeBar": False}
    )

with report_column:

    st.markdown(
        '<div class="panel-title">Recent Violation Report</div>',
        unsafe_allow_html=True
    )

    active_monitor = st.session_state.monitor

    if active_monitor is not None:

        report = active_monitor.get_log()

        if not report.empty:

            st.dataframe(
                report.iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

            csv_data = report.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Compliance Report (CSV)",
                data=csv_data,
                file_name="site_sentinel_report.csv",
                mime="text/csv"
            )

        else:
            st.info(
                "No violations have been logged yet."
            )

    else:
        st.info(
            "Run monitoring to generate analytics."
        )