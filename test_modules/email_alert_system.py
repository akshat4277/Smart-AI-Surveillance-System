import cv2
import winsound
import os
import csv
import easyocr
import smtplib

from email.message import EmailMessage
from ultralytics import YOLO

# -------------------------------
# EMAIL CONFIGURATION
# -------------------------------

SENDER_EMAIL = "coolboy43136@gmail.com"
APP_PASSWORD = "awxk xfmq gjro dddf"

RECEIVER_EMAIL = "coolboy43136@gmail.com"

# -------------------------------
# LOAD MODELS
# -------------------------------

model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en'])

# -------------------------------
# CREATE SNAPSHOT FOLDER
# -------------------------------

if not os.path.exists("snapshots"):
    os.makedirs("snapshots")

# -------------------------------
# CREATE CSV LOG FILE
# -------------------------------

log_file = "intrusion_log.csv"

if not os.path.exists(log_file):

    with open(log_file, mode='w', newline='') as file:

        writer = csv.writer(file)
        writer.writerow(["Time", "Event", "Snapshot"])

# -------------------------------
# VARIABLES
# -------------------------------

drawing = False

x1, y1 = -1, -1
x2, y2 = -1, -1

intrusion_active = False

snapshot_count = 0

# -------------------------------
# MOUSE CALLBACK
# -------------------------------

def draw_rectangle(event, x, y, flags, param):

    global x1, y1, x2, y2, drawing

    if event == cv2.EVENT_LBUTTONDOWN:

        drawing = True
        x1, y1 = x, y

    elif event == cv2.EVENT_MOUSEMOVE:

        if drawing:
            x2, y2 = x, y

    elif event == cv2.EVENT_LBUTTONUP:

        drawing = False
        x2, y2 = x, y

# -------------------------------
# SEND EMAIL FUNCTION
# -------------------------------

def send_email(timestamp, snapshot_path):

    msg = EmailMessage()

    msg["Subject"] = "⚠️ Intrusion Detected"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL

    msg.set_content(
        f"Intrusion detected at {timestamp}.\n\nSnapshot attached."
    )

    # Attach snapshot
    with open(snapshot_path, "rb") as f:

        file_data = f.read()
        file_name = os.path.basename(snapshot_path)

    msg.add_attachment(
        file_data,
        maintype="image",
        subtype="jpeg",
        filename=file_name
    )

    # Send email
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:

        smtp.login(SENDER_EMAIL, APP_PASSWORD)

        smtp.send_message(msg)

    print("Email Sent Successfully")

# -------------------------------
# OPEN VIDEO
# -------------------------------

video = cv2.VideoCapture("test.mp4")

cv2.namedWindow("AI Intrusion Detection")

cv2.setMouseCallback(
    "AI Intrusion Detection",
    draw_rectangle
)

# -------------------------------
# MAIN LOOP
# -------------------------------

while True:

    ret, frame = video.read()

    if not ret:
        break

    intrusion_detected = False

    # YOLO Detection
    results = model(frame)

    # Draw restricted zone
    if x1 != -1 and y1 != -1:

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

    # Process detections
    for box in results[0].boxes:

        class_id = int(box.cls[0])

        # PERSON ONLY
        if class_id == 0:

            px1, py1, px2, py2 = map(
                int,
                box.xyxy[0]
            )

            # Draw person box
            cv2.rectangle(
                frame,
                (px1, py1),
                (px2, py2),
                (0, 255, 0),
                2
            )

            # Center point
            center_x = (px1 + px2) // 2
            center_y = (py1 + py2) // 2

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (255, 0, 0),
                -1
            )

            # Intrusion Check
            if (
                min(x1, x2) < center_x < max(x1, x2)
                and
                min(y1, y2) < center_y < max(y1, y2)
            ):

                intrusion_detected = True

                cv2.putText(
                    frame,
                    "INTRUSION DETECTED!",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

    # Trigger alert only ONCE
    if intrusion_detected and not intrusion_active:

        intrusion_active = True

        # Beep
        winsound.Beep(1000, 500)

        # Snapshot
        snapshot_count += 1

        snapshot_name = f"intrusion_{snapshot_count}.jpg"

        snapshot_path = f"snapshots/{snapshot_name}"

        cv2.imwrite(snapshot_path, frame)

        # OCR Timestamp
        timestamp_region = frame[0:80, 0:300]

        ocr_results = reader.readtext(timestamp_region)

        current_time = "Unknown"

        for result in ocr_results:

            detected_text = result[1]

            if ":" in detected_text or "/" in detected_text:

                current_time = detected_text
                break

        # CSV Logging
        with open(log_file, mode='a', newline='') as file:

            writer = csv.writer(file)

            writer.writerow([
                current_time,
                "Intrusion Detected",
                snapshot_name
            ])

        print("Snapshot Saved")
        print("Log Updated")

        # SEND EMAIL
        send_email(current_time, snapshot_path)

    # Reset flag
    if not intrusion_detected:

        intrusion_active = False

    # Show video
    cv2.imshow(
        "AI Intrusion Detection",
        frame
    )

    # ESC to Exit
    if cv2.waitKey(25) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()