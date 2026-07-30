# 🦺 AI Construction Site Safety Monitor

> Real-time AI-powered construction site safety monitoring using YOLOv8, OpenCV, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-orange)

---

# 📌 Overview

Construction sites are among the most hazardous workplaces. Manual monitoring of Personal Protective Equipment (PPE) compliance is time-consuming and prone to human error.

This project automates construction site monitoring by using a YOLOv8 object detection model to identify workers, helmets, masks, safety vests, vehicles, and machinery from video streams. It generates real-time alerts for PPE violations and unauthorized access into restricted zones while maintaining a live violation log and compliance dashboard.

---

# 🎯 Problem Statement

Build an intelligent monitoring system capable of:

- Detecting workers in real time
- Detecting PPE compliance
- Identifying missing safety equipment
- Monitoring restricted zones
- Logging incidents
- Generating compliance reports

---

# 🚀 Features

## ✅ Real-Time PPE Detection

Detects:

- Hardhat
- Safety Vest
- Mask
- Person
- Vehicle
- Machinery
- Safety Cone

---

## 🚨 PPE Violation Detection

Automatically flags workers without:

- Hardhat
- Mask
- Safety Vest

Violation boxes are highlighted in red.

---

## 🚧 Restricted Zone Monitoring

A configurable virtual restricted area is drawn on the video.

Whenever a detected person enters this region, the system immediately raises an alert.

---

## 📹 Video Processing

Supports

- Uploaded Videos
- Webcam Input
- Live Frame Processing
- Real-Time Detection

---

## 📊 Live Dashboard

The Streamlit dashboard displays

- Live Video Feed
- Total Violations
- Recent Alerts
- Violation Log
- CSV Export

---

## 📁 Compliance Report

Every detected violation is logged with

- Timestamp
- Violation Type
- Confidence Score

The report can be exported as CSV.

---

# 🧠 AI Model

This project uses a pretrained YOLOv8 PPE detection model.

Classes detected:

| ID | Class |
|----|--------|
|0|Hardhat|
|1|Mask|
|2|NO-Hardhat|
|3|NO-Mask|
|4|NO-Safety Vest|
|5|Person|
|6|Safety Cone|
|7|Safety Vest|
|8|Machinery|
|9|Vehicle|

---

# 🛠 Tech Stack

| Technology | Purpose |
|------------|----------|
|Python|Backend|
|YOLOv8|Object Detection|
|OpenCV|Video Processing|
|Streamlit|Dashboard|
|Pandas|Violation Logs|
|NumPy|Frame Operations|
|Pillow|Image Handling|

---

# 📂 Project Structure

```
event/
│
├── app.py
├── detector.py
├── requirements.txt
├── README.md
├── PROJECT_DESCRIPTION.md
│
├── models/
│   └── best.pt
│
└── pages/
    └── Dashboard_UI.py
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/construction-site-safety-monitor.git
```

Enter the project

```bash
cd construction-site-safety-monitor
```

Create virtual environment

```bash
python -m venv facevenv
```

Activate

Windows

```bash
facevenv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Run

```bash
streamlit run app.py
```

Open

```
http://localhost:8501
```

---

# 📈 Workflow

```
Video/Webcam
      │
      ▼
OpenCV Frame Capture
      │
      ▼
YOLOv8 PPE Detection
      │
      ▼
Detect Objects
      │
      ▼
Violation Check
      │
      ▼
Restricted Zone Check
      │
      ▼
Dashboard Update
      │
      ▼
CSV Logging
```

---

# 📸 Detection Pipeline

```
Input Video

↓

YOLOv8

↓

Persons
Helmet
Vest
Mask
Vehicles
Machinery

↓

Violation Detection

↓

Bounding Boxes

↓

Dashboard

↓

Violation Report
```

---

# 💡 Future Improvements

- Face Recognition
- Worker Identification
- Attendance Integration
- Multi-Camera Support
- Email Alerts
- SMS Notifications
- WhatsApp Alerts
- Heatmaps
- PPE Analytics
- Safety Score Prediction
- Cloud Deployment
- Database Storage
- Edge AI Optimization

---

# 👨‍💻 Team Contribution

### AI & Computer Vision

- YOLOv8 integration
- PPE detection
- Violation detection
- Restricted zone monitoring

### Backend

- OpenCV pipeline
- Video processing
- CSV logging

### Frontend

- Streamlit dashboard
- Live statistics
- Interactive controls

### Documentation

- Project architecture
- Setup guide
- User documentation

---

# 📚 References

- Ultralytics YOLOv8
- OpenCV Documentation
- Streamlit Documentation
- Roboflow Universe
- Hugging Face PPE Models

---

# 🏆 Hackathon Value

✔ Real-time AI

✔ Practical Industry Use Case

✔ Computer Vision

✔ Dashboard Analytics

✔ Automated Safety Monitoring

✔ Easy Deployment

✔ Scalable Architecture

---

# 📜 License

This project is developed for educational and hackathon purposes.

---

# ⭐ If you found this project useful, consider giving it a star.