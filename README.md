# Real-Time License Plate Recognition System

**Author:** Abhinav Lanka

## Overview

This project implements a real-time License Plate Recognition (LPR) system that connects to an IP camera or video feed, detects vehicles, identifies license plates, extracts plate numbers using OCR, and stores results while preventing duplicate detections.

The system uses **YOLOv8 for vehicle detection, a YOLO-based license plate detection model, OpenCV for image processing, and Tesseract OCR for text recognition**.

---

## System Pipeline

Video/IP Camera Feed → Vehicle Detection (YOLOv8) → License Plate Detection → Plate Cropping → Image Preprocessing → OCR (Tesseract) → Duplicate Detection → Store Results → Post-processing

---

## Approach

### 1. Capturing IP Camera Feed

* Used OpenCV to capture live video from an IP camera or video file.
* Implemented error handling to safely exit if the stream fails.

### 2. Vehicle Detection

* YOLOv8 was used to detect vehicles in each frame.
* Frames without vehicles were skipped to improve performance.

### 3. License Plate Detection

* A YOLO-based license plate detection model was used.
* Detected plates were cropped and passed for preprocessing and OCR.

### 4. Duplicate Prevention

* Generated a hash for each detected plate image.
* If the same plate image appeared again, it was skipped to avoid duplicate processing.

### 5. Double Verification

* Plate detection model was run again on cropped plates to remove false positives.

### 6. Preprocessing for OCR

* Converted plate image to grayscale.
* Upscaled the image for better OCR accuracy.
* Applied thresholding for clearer text extraction.

### 7. OCR with Tesseract

* Used Tesseract OCR to extract plate text.
* Filtered unwanted characters.
* Ensured at least three valid characters before accepting a detection.

### 8. Storing and Displaying Results

* Saved detected plate images with timestamp and plate number as filename.
* Stored plate numbers in **detected_plates.txt**.
* Displayed real-time video with bounding boxes.

### 9. Post-processing Similar Plates

* When the program exits, **finalPlates.py** groups similar detected plate texts.
* Updates detected_plates.txt with the most likely valid plate numbers.

---

## Technologies Used

* Python
* OpenCV
* YOLOv8 (Ultralytics)
* Tesseract OCR
* NumPy
* Computer Vision
* Image Processing

---

## Major Challenges Faced

1. False positives in license plate detection.
2. Low OCR accuracy due to small or blurry plates.
3. Duplicate plate detections across frames.
4. Incorrect OCR characters.
5. Multiple detections of the same plate.

These were solved using double detection, image preprocessing, hashing, and post-processing grouping.

---

## How to Run

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Install Tesseract OCR:

* Windows: Install from Tesseract official installer
* Mac:

```
brew install tesseract
```

3. Run the program:

```
python LPR.py
```

4. Press **q** to stop and run final plate grouping.

---

## Applications

* Smart Parking Systems
* Traffic Monitoring
* Toll Booth Automation
* Security Surveillance
* Vehicle Tracking Systems

---

## Future Improvements

* Train custom license plate detection model
* Improve OCR accuracy using deep learning OCR
* Store results in a database
* Deploy as a web application
* Real-time dashboard for detected vehicles

---

## Project Structure

```
LicensePlateRecognition/
│
├── LPR.py
├── finalPlates.py
├── detected_plates.txt
├── requirements.txt
├── README.md
├── .gitignore
├── LP-detection.pt
├── yolov8n.pt
└── plates/
```
