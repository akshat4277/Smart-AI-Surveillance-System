import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Load CCTV video
video = cv2.VideoCapture("test.mp4")

while True:
    ret, frame = video.read()

    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    # Draw detections on frame
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("AI Surveillance", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(25) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()