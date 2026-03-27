import cv2
import pytesseract
import os
import hashlib
from ultralytics import YOLO
from datetime import datetime  

# Loaded YOLO models and Tesseract path 
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
vehicle_model = YOLO("yolov8n.pt") 
plate_model = YOLO("LP-detection.pt")   

# Capturing IP camera feed(TestVideo.mp4 can be replaced with any Live IP cam link) 
camera_url = "TestVideo.mp4"

cap = cv2.VideoCapture(camera_url,cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("Error: Cannot open camera stream")
    exit()

# Created folder/file for detected plate images and text
os.makedirs("plates", exist_ok=True)
detected_text_file = "detected_plates.txt"

# Tracking detected plate hashes (for duplicates)
detected_plate_hashes = set()

def compute_image_hash(image):
    return hashlib.md5(image.tobytes()).hexdigest()

# Vehicle and License Plate Detection
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to retrieve frame")
        break

    # Detects vehicles
    vehicle_results = vehicle_model(frame)
    vehicles_detected = False  

    for result in vehicle_results:
        if len(result.boxes) > 0:  
            vehicles_detected = True
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Skip further processing on frame if no vehicles are detected
    if not vehicles_detected:
        continue

    # Detects license plates (first pass)
    plate_results = plate_model(frame)
    for result in plate_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Ensure valid cropping for plates
            if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
                continue

            plate_img = frame[y1:y2, x1:x2]

            # Compute hash of the plate image to check for duplicates as much as possible
            img_hash = compute_image_hash(plate_img)
            if img_hash in detected_plate_hashes:
                continue  

            # Double-checking the detected plate using YOLO again (second pass)
            second_pass_results = plate_model(plate_img)
            if not second_pass_results[0].boxes:
                continue  

            # Preprocessing for OCR
            gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            _, binary = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # OCR using Tesseract with character filtering
            plate_text = pytesseract.image_to_string(binary, config='--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')

            # Clean OCR output
            plate_text = plate_text.strip().replace(" ", "").replace("\n", "")

            # Validate the OCR result (minimum 3 valid characters)
            if plate_text and len(plate_text) > 3:
                detected_plate_hashes.add(img_hash)  

                # Store image with detected text
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                plate_filename = f"plates/{plate_text}_{timestamp}.jpg"
                cv2.imwrite(plate_filename, plate_img)

                # Save text to file
                with open(detected_text_file, "a") as f:
                    f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {plate_text}\n")

                # Draws bounding box and detected text
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, plate_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Show the main video feed
    display_frame = cv2.resize(frame, (1280, 720))  # Resize for better visualization
    cv2.imshow("License Plate Recognition", display_frame)

    # Press 'q' to quit and run finalPlates.py to group similar plate_text if required
    if cv2.waitKey(1) & 0xFF == ord('q'):
        import subprocess
        subprocess.run(["python", "finalPlates.py"])

        break

cap.release()
cv2.destroyAllWindows()




