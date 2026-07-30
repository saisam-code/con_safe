<<<<<<< HEAD
# 🦺 AI Construction Site Safety Monitor

Real-time PPE (helmet/vest) compliance detection + restricted-zone intrusion
alerts, built with YOLOv8 + OpenCV + Streamlit.

Built for HACKSPIRIT 2K26 — Problem Statement 4: *AI Construction Site Safety
Monitoring*.

---

## 1. What this covers vs. the problem statement

| Requirement in PS4 | Where it's handled |
|---|---|
| Detect missing PPE | `detector.py` — YOLO classes `no-helmet` / `no-vest` |
| Unauthorized access | `detector.py` — `RESTRICTED_ZONE` polygon + `pointPolygonTest` |
| Real-time alerts | Red overlay boxes + on-screen text in the video feed |
| Compliance reports | `app.py` — live log table + CSV export |
| Interactive dashboard | `app.py` — Streamlit UI |

Hazardous worker behavior / unsafe machinery detection is a stretch goal —
mention it as "future scope" if judges ask, don't try to build it tonight.

---

## 2. Setup (do this first — needs internet)

```bash
cd safety-monitor
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. The model — already picked, no training needed

We're using this public pretrained model:
**https://universe.roboflow.com/testcasque/ppe-detection-qlq3d**

- 5,140 images, YOLOv8m, mAP@50 53.4%, CC BY 4.0 license
- 10 classes: `helmet`, `vest`, `goggles`, `boots`, `gloves`, and their
  `no-*` counterparts (`no-helmet`, `no-vest`, etc.)
- It has **no `person` class**, so `detector.py` pairs it with a small
  local YOLOv8n (COCO) model just for detecting people for the zone check.
  This is already wired up — nothing to configure here.

### Get a free Roboflow API key

1. Go to https://app.roboflow.com and sign up (free tier is enough)
2. Go to **Settings → API Keys** (or `https://app.roboflow.com/settings/api`)
3. Copy your **Private API Key**
4. Paste it into the Streamlit sidebar when you run the app, or pass it via
   `--api-key` on the CLI

No `.pt` file to download, no training step, no `CLASS_NAMES` editing —
the classes above are already hardcoded in `detector.py` to match this
exact dataset.

**Note:** this calls Roboflow's hosted inference API over the network, so
you need internet during the actual demo (not just setup). If your venue
wifi is unreliable, test this early and have a recorded screen-capture
backup of a working run, just in case.

### If you have 20 spare minutes: fine-tune your own (optional, more impressive)

If you want to say "we fine-tuned it ourselves" instead of "we used a
hosted model": on the dataset page, use **Download Dataset → format
YOLOv8**, then:

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="path/to/data.yaml", epochs=15, imgsz=640)
# best weights saved to runs/detect/train/weights/best.pt
```

This is optional — the hosted-API approach above is faster and fully
sufficient for the demo.

## 4. Get demo video (no rights issues)

Use royalty-free stock footage — **do not use random scraped accident/safety
footage**, same reasoning as before with real accident data:

- **Pexels** (pexels.com) — search "construction site", "workers helmet"
- **Pixabay** (pixabay.com) — same search terms
- **Videvo** (videvo.net)

Download 1–2 short clips (30–60 sec), one showing compliant workers and one
showing someone without a helmet, for contrast in your demo.

## 5. Calibrate the restricted zone

Open `detector.py`, find `RESTRICTED_ZONE`. The four (x, y) points define a
polygon in pixel coordinates. Run your video once, pause on a frame, and
eyeball coordinates for whatever area you want to mark "restricted" (e.g. a
crane zone, an edge, a pit). Adjust the four points to roughly outline it.

## 6. Run it

**Quick CLI test (no UI, fastest way to check the model works):**
```bash
python detector.py --source path/to/demo_video.mp4 --api-key YOUR_ROBOFLOW_KEY
```

**Full dashboard (this is what you demo to judges):**
```bash
streamlit run app.py
```
Then in the sidebar: paste your Roboflow API key, pick "Upload video",
select your clip, click **Start Monitoring**. You'll see the annotated
feed, live violation counter, log table, and a CSV download button once
it finishes.

The first run will also auto-download `yolov8n.pt` (a few MB, for the
person/zone detector) — needs internet, happens once, then it's cached.

---

## 7. Pitch script for judges

> "Manual safety supervision on construction sites is inconsistent and
> doesn't scale. We built a real-time monitoring system with a dual-model
> pipeline: a YOLOv8 model trained on a public PPE dataset detects whether
> workers are wearing helmets, vests, goggles, gloves, and boots, while a
> second lightweight local model detects people and checks whether they've
> entered a restricted zone. OpenCV handles frame processing and overlay
> rendering, and every violation is logged with a timestamp and surfaced on
> a live Streamlit dashboard — giving safety officers a compliance report
> instead of having to patrol manually. With access to more sensor data —
> like machinery telemetry — this could extend to predictive maintenance and
> hazard forecasting, which is the direction we'd take it next."

If asked "is this trained on real accident data" — be upfront, same honest
answer as before:

> "We used public, royalty-free construction footage and a PPE dataset from
> Roboflow for training/testing, since proprietary site-safety footage
> requires institutional licensing. The detection pipeline is
> dataset-agnostic, so it would directly extend to a company's real CCTV
> footage in production."

---

## 8. If something breaks 20 minutes before demo

- **Model won't load / wrong classes** → double check `CLASS_NAMES` in
  `detector.py` matches your dataset's `data.yaml` exactly, including order.
- **Too slow / laggy on CPU** → use `yolov8n` (nano, smallest/fastest
  variant), lower video resolution, or pre-process/resize the demo video to
  640px width before running.
- **Streamlit crashes on video upload** → fall back to the CLI runner
  (`python detector.py --source video.mp4`) which uses OpenCV's own window —
  more reliable if you're short on time, and still a solid live demo.
=======
# con_safe
>>>>>>> 11e45783db0234a04e9e25521c216125e9c2542d
