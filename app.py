import streamlit as st
import cv2
from ultralytics import YOLO
import tempfile
from datetime import datetime
import os
import csv
import re
import easyocr
import smtplib
import winsound
import pandas as pd

from email.message import EmailMessage

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="AI Surveillance System",
    layout="wide"
)

# -----------------------------------
# LOAD YOLO MODEL
# -----------------------------------

model = YOLO("yolov8n.pt")

# -----------------------------------
# LOAD EASYOCR
# -----------------------------------

reader = easyocr.Reader(['en'])

# -----------------------------------
# EMAIL CONFIGURATION
# -----------------------------------

SENDER_EMAIL = "YOUR_GMAIL@gmail.com"

APP_PASSWORD = "YOUR_16_DIGIT_APP_PASSWORD"

RECEIVER_EMAIL = "YOUR_GMAIL@gmail.com"

# -----------------------------------
# CREATE SNAPSHOT FOLDER
# -----------------------------------

if not os.path.exists("snapshots"):
    os.makedirs("snapshots")

# -----------------------------------
# CREATE CSV LOG FILE
# -----------------------------------

log_file = "intrusion_log.csv"

if not os.path.exists(log_file):

    with open(log_file, mode='w', newline='') as file:

        writer = csv.writer(file)

        writer.writerow([
            "Time",
            "Event",
            "Snapshot"
        ])

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown(
    """
    <style>

    video {
        width: 500px !important;
        height: auto !important;
        display: block;
        margin-left: auto;
        margin-right: auto;
        border-radius: 12px;
        border: 2px solid #4CAF50;
    }

    .footer {
        text-align: center;
        color: gray;
        padding-top: 20px;
        padding-bottom: 10px;
        font-size: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------
# HEADER
# -----------------------------------

st.title("AI-Based Intelligent Surveillance and Intrusion Detection System")

st.subheader(
    "Developed using YOLOv8, OpenCV, EasyOCR, and Automated Alert Systems"
)

# -----------------------------------
# ABOUT PROJECT
# -----------------------------------

st.markdown("""
## About the Project

This project was developed as part of internship work inspired by surveillance and defense-oriented monitoring systems at DRDO SSPL.

## Features

- YOLOv8 based human detection
- Custom restricted zone selection
- Intrusion detection system
- OCR timestamp extraction
- Snapshot generation
- CSV logging
- Automated email alerts
- Sound alert system

The objective of this project is to create an intelligent surveillance system capable of detecting unauthorized intrusions in restricted areas using CCTV footage and AI.
""")

# -----------------------------------
# SAMPLE VIDEO DOWNLOAD
# -----------------------------------

st.header("Download Sample CCTV Footage")

if os.path.exists("sample_videos/sample_cctv.mp4"):

    with open(
        "sample_videos/sample_cctv.mp4",
        "rb"
    ) as file:

        st.download_button(
            label="Download Sample CCTV Video",
            data=file,
            file_name="sample_cctv.mp4",
            mime="video/mp4"
        )

else:

    st.warning(
        "Sample CCTV video not found."
    )
# -----------------------------------
# MOUSE ZONE VARIABLES
# -----------------------------------

drawing = False
ix, iy = -1, -1
fx, fy = -1, -1

# -----------------------------------
# MOUSE FUNCTION
# -----------------------------------

def draw_rectangle(event, x, y, flags, param):

    global ix, iy, fx, fy, drawing

    if event == cv2.EVENT_LBUTTONDOWN:

        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:

        if drawing:
            fx, fy = x, y

    elif event == cv2.EVENT_LBUTTONUP:

        drawing = False
        fx, fy = x, y

# -----------------------------------
# VIDEO UPLOAD
# -----------------------------------

st.header("Upload CCTV Footage")

uploaded_file = st.file_uploader(
    "Upload Video",
    type=["mp4", "avi", "mov"]
)

# -----------------------------------
# MAIN PROCESSING
# -----------------------------------

if uploaded_file is not None:

    st.success("Video Uploaded Successfully!")

    # Read video bytes
    video_bytes = uploaded_file.read()

    # Show uploaded video preview
    st.video(video_bytes)

    # Save uploaded video temporarily
    temp_video = tempfile.NamedTemporaryFile(delete=False)

    temp_video.write(video_bytes)

    # -----------------------------------
    # START BUTTON
    # -----------------------------------

    start_button = st.button("Start AI Surveillance")

    if start_button:

        st.warning("Select Restricted Zone")

        # Open video
        cap = cv2.VideoCapture(temp_video.name)

        ret, first_frame = cap.read()

        cap.release()

        clone = first_frame.copy()

        # OpenCV window
        cv2.namedWindow("Select Restricted Zone")

        cv2.setMouseCallback(
            "Select Restricted Zone",
            draw_rectangle
        )

        while True:

            temp = clone.copy()

            if ix != -1 and iy != -1:

                cv2.rectangle(
                    temp,
                    (ix, iy),
                    (fx, fy),
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Select Restricted Zone",
                temp
            )

            key = cv2.waitKey(1)

            # ENTER key
            if key == 13:
                break

        cv2.destroyAllWindows()

        st.success("Restricted Zone Selected!")

        # -----------------------------------
        # START AI DETECTION
        # -----------------------------------

        cap = cv2.VideoCapture(temp_video.name)

        frame_placeholder = st.empty()

        # Speed Optimization
        frame_count = 0

        # Intrusion State
        intrusion_active = False

        # Current Session Snapshots
        session_snapshots = []

        # Current Session Logs
        session_logs = []

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # -----------------------------------
            # SKIP FRAMES FOR SPEED
            # -----------------------------------

            frame_count += 1

            if frame_count % 3 != 0:
                continue

            # -----------------------------------
            # RESET DETECTION FLAG
            # -----------------------------------

            intrusion_detected = False

            # YOLO detection
            results = model(frame)

            # Draw restricted zone
            cv2.rectangle(
                frame,
                (ix, iy),
                (fx, fy),
                (0, 0, 255),
                2
            )

            # -----------------------------------
            # PROCESS DETECTIONS
            # -----------------------------------

            for box in results[0].boxes:

                class_id = int(box.cls[0])

                # PERSON ONLY
                if class_id == 0:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    # Draw person box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Label
                    cv2.putText(
                        frame,
                        "Person",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    # Center point
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Draw center point
                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        5,
                        (255, 0, 0),
                        -1
                    )

                    # -----------------------------------
                    # INTRUSION CHECK
                    # -----------------------------------

                    if (
                        min(ix, fx) < center_x < max(ix, fx)
                        and
                        min(iy, fy) < center_y < max(iy, fy)
                    ):

                        intrusion_detected = True

                        # Alert text
                        cv2.putText(
                            frame,
                            "INTRUSION DETECTED!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3
                        )

                        # -----------------------------------
                        # SAVE ONLY ONCE PER INTRUSION
                        # -----------------------------------

                        if not intrusion_active:

                            intrusion_active = True

                            # -----------------------------------
                            # SOUND ALERT
                            # -----------------------------------

                            winsound.Beep(1000, 700)
                            # -----------------------------------
                            # AUTOMATIC TIMESTAMP DETECTION
                            # -----------------------------------
                            height, width, _ = frame.shape
                            # Top-left timestamp area
                            top_left_region = frame[
                                 0:80,
                                 0:300
                                 ]
                            # Top-right timestamp area
                            top_right_region = frame[
                                 0:80,
                                 width-300:width
                                 ]
                            # -----------------------------------
                            # PREPROCESS LEFT REGION
                            # -----------------------------------
                            left_gray = cv2.cvtColor(
                                 top_left_region,
                                 cv2.COLOR_BGR2GRAY
                                 )
                            left_thresh = cv2.threshold(
                                 left_gray,
                                 150,
                                 255,
                                 cv2.THRESH_BINARY
                                 )[1]
                            # -----------------------------------
                            # PREPROCESS RIGHT REGION
                            #  -----------------------------------
                            right_gray = cv2.cvtColor(
                                 top_right_region,
                                 cv2.COLOR_BGR2GRAY
                                 )
                            right_thresh = cv2.threshold(
                                 right_gray,
                                 150,
                                 255,
                                 cv2.THRESH_BINARY
                                 )[1]
                            # -----------------------------------
                            #  OCR LEFT SIDE
                            # -----------------------------------
                            left_results = reader.readtext(
                                 left_thresh
                                 )
                            #-----------------------------------
                            # OCR RIGHT SIDE
                            # -----------------------------------
                            right_results = reader.readtext(
                                right_thresh
                                )
                            timestamp = datetime.now().strftime(
                                "%Y-%m-%d %H-%M-%S"
                                )
                            # -----------------------------------
                            # # EXTRACT TEXT FROM LEFT SIDE
                            # -----------------------------------
                            left_text = ""
                            for result in left_results:
                                 left_text += result[1] + " "
                            left_text = left_text.strip()
                                 # -----------------------------------
                                 # EXTRACT TEXT FROM RIGHT SIDE
                                 # -----------------------------------
                            right_text = ""
                            for result in right_results:
                                right_text += result[1] + " "
                            right_text = right_text.strip()
                                # -----------------------------------
                                # CHECK FOR VALID TIMESTAMP
                                # -----------------------------------
                            if ":" in left_text:
                                timestamp = left_text
                            elif ":" in right_text:
                                 timestamp = right_text

                            # -----------------------------------
                            # CREATE SNAPSHOT NAME
                            # -----------------------------------

                            # Clean timestamp for filename
                            
                            safe_timestamp = re.sub(
                                r'[^A-Za-z0-9_-]',
                                '_',
                                timestamp
                                )

                            snapshot_name = (
                                f"intrusion_{safe_timestamp}.jpg"
                            )

                            snapshot_path = (
                                f"snapshots/{snapshot_name}"
                            )

                            # -----------------------------------
                            # SAVE SNAPSHOT
                            # -----------------------------------

                            cv2.imwrite(
                                snapshot_path,
                                frame
                            )

                            # Add to current session list
                            session_snapshots.append(
                                snapshot_path
                            )

                            # -----------------------------------
                            # WRITE CSV LOG
                            # -----------------------------------

                            with open(
                                log_file,
                                mode='a',
                                newline=''
                            ) as file:

                                writer = csv.writer(file)

                                writer.writerow([
                                    timestamp,
                                    "Intrusion Detected",
                                    snapshot_name
                                ])

                            # Add to current session logs
                            session_logs.append({
                                "Time": timestamp,
                                "Event": "Intrusion Detected",
                                "Snapshot": snapshot_name
                            })

                            # -----------------------------------
                            # SEND EMAIL ALERT
                            # -----------------------------------

                            try:

                                msg = EmailMessage()

                                msg["Subject"] = (
                                    "AI Surveillance Alert"
                                )

                                msg["From"] = SENDER_EMAIL

                                msg["To"] = RECEIVER_EMAIL

                                msg.set_content(
                                    f"""
Intrusion Detected!

Timestamp: {timestamp}

Snapshot Attached.
"""
                                )

                                # Attach snapshot
                                with open(
                                    snapshot_path,
                                    "rb"
                                ) as img:

                                    img_data = img.read()

                                    msg.add_attachment(
                                        img_data,
                                        maintype="image",
                                        subtype="jpeg",
                                        filename=snapshot_name
                                    )

                                # Send email
                                with smtplib.SMTP_SSL(
                                    "smtp.gmail.com",
                                    465
                                ) as smtp:

                                    smtp.login(
                                        SENDER_EMAIL,
                                        APP_PASSWORD
                                    )

                                    smtp.send_message(msg)

                                print("Email Alert Sent!")

                            except Exception as e:

                                print("Email Error:", e)

            # -----------------------------------
            # RESET INTRUSION STATE
            # -----------------------------------

            if not intrusion_detected:
                intrusion_active = False

            # Convert frame to RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Show processed frame
            frame_placeholder.image(
                frame,
                channels="RGB",
                width=500
            )

        cap.release()

        st.success("AI Surveillance Completed!")

        # -----------------------------------
        # CURRENT SESSION SNAPSHOTS
        # -----------------------------------

        st.header("Current Session Intrusion Snapshots")

        if len(session_snapshots) > 0:

            cols = st.columns(3)

            for index, image_path in enumerate(
                reversed(session_snapshots)
            ):

                with cols[index % 3]:

                    st.image(
                        image_path,
                        caption=os.path.basename(image_path),
                        use_container_width=True
                    )

        else:

            st.info(
                "No intrusion detected in current session."
            )

        # -----------------------------------
        # CURRENT SESSION LOGS
        # -----------------------------------

        st.header("Current Session Intrusion Logs")

        if len(session_logs) > 0:

            # Create dataframe
            log_df = pd.DataFrame(session_logs)

            # Show latest first
            log_df = log_df.iloc[::-1]

            # Display logs
            st.dataframe(
                log_df,
                use_container_width=True
            )

            # Download logs
            csv_data = log_df.to_csv(index=False)

            st.download_button(
                label="Download Current Session Logs",
                data=csv_data,
                file_name="current_session_logs.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "No intrusion logs for current session."
            )

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Developed by <b>Akshat Jain</b> |
        AI-Based Surveillance System |
        DRDO SSPL Internship Project 2026
    </div>
    """,
    unsafe_allow_html=True
)