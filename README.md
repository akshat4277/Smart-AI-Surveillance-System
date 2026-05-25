# AI-Based Intelligent Surveillance and Intrusion Detection System

## Overview

This project is an AI-powered surveillance system developed using YOLOv8, OpenCV, EasyOCR, and Streamlit.

The system detects human intrusion inside restricted zones from CCTV footage and automatically generates alerts, snapshots, logs, and email notifications.

---

## Features

- YOLOv8 Human Detection
- Restricted Zone Intrusion Detection
- Snapshot Generation
- OCR Timestamp Detection
- Automated Email Alert System
- Sound Alert System
- CSV Logging
- Streamlit-Based Dashboard
- Sample CCTV Video Download
- Current Session Snapshot Gallery
- Current Session Intrusion Logs

---

## Technologies Used

- Python
- YOLOv8
- OpenCV
- EasyOCR
- Streamlit
- Pandas
- SMTP Email System

---

## Installation

Install all dependencies:

```bash
pip install -r requirements.txt

Run the application:

python -m streamlit run app.py

Project Structure

AI_Surveillance_Project/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── yolov8n.pt
│
├── sample_videos/
│ └── sample_cctv.mp4
│
├── snapshots/
│
├── test_modules/

How It Works
Upload CCTV footage
Select restricted zone
YOLOv8 detects humans
Intrusion is detected when a person enters the restricted area
System:
Saves snapshot
Generates log
Sends email alert
Plays sound alert
Dashboard displays:
Current session snapshots
Current session logs
Future Improvements
Live CCTV / RTSP Stream Support
Cloud Deployment
Multi-Camera Monitoring
Advanced Dashboard Analytics
Mobile-Friendly Web Interface
Developed By

Akshat Jain