import cv2
import easyocr

# Initialize OCR Reader
reader = easyocr.Reader(['en'])

# Open CCTV video
video = cv2.VideoCapture("test.mp4")

# Read first frame
ret, frame = video.read()

if ret:

    # Crop timestamp region
    # Adjust coordinates if needed
    timestamp_region = frame[0:80, 0:300]

    # OCR detection
    results = reader.readtext(timestamp_region)

    # Print detected text
    for result in results:
        print("Detected Text:", result[1])

    # Show cropped region
    cv2.imshow("Timestamp Region", timestamp_region)

    cv2.waitKey(0)

video.release()
cv2.destroyAllWindows()