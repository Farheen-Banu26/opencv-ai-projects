# OpenCV Computer Vision Projects

This repository contains a collection of computer vision projects developed using **Python and OpenCV**, focusing on real-time image and video analysis.  
The projects demonstrate both **classical computer vision techniques** and **practical applications** commonly used in industry scenarios such as surveillance, security, and automation.

This repository contains multiple computer vision projects implemented using Python, OpenCV, and deep learning techniques.

## Included Modules
- Face Detection and Tracking
- Face Recognition using LBPH
- Color-Based Object Tracking
- Moving Object Detection
- Vehicle Detection and Traffic Density Analysis (YOLO)


## Projects Covered

### 1. Face Detection and Tracking
- Implemented real-time face detection using **Haar Cascade Classifier**.
- Processed live webcam and video input to detect human faces accurately.
- Applied grayscale conversion and multi-scale detection for improved performance.
- Used bounding boxes to visually track detected faces in real time.

**Key Concepts:**
- Haar Cascades  
- Multi-scale detection  
- Real-time video processing  

---

### 2. Face Recognition System
- Built a complete face recognition pipeline using **OpenCV Contrib (LBPH algorithm)**.
- Implemented dataset creation by capturing face images through a webcam.
- Trained a face recognition model using **Local Binary Pattern Histogram (LBPH)**.
- Performed real-time face recognition with confidence-based classification.
- Displayed recognized users and labeled unknown faces appropriately.

**Key Concepts:**
- Dataset creation  
- LBPH Face Recognizer  
- Model training and inference  
- Confidence thresholding  

---

### 3. Color-Based Object Tracking
- Developed a real-time color object tracking system using the **HSV color space**.
- Applied color masking, morphological operations, and contour detection.
- Tracked objects based on color and calculated object center positions.
- Used trackbars to dynamically tune HSV threshold values.
- Visualized detected objects using bounding boxes and center points.

**Key Concepts:**
- HSV color space  
- Color segmentation  
- Contour detection  
- Morphological operations  

---

### 4. Moving Object Detection
- Implemented motion detection using **background subtraction techniques**.
- Processed video streams to detect moving objects in surveillance scenarios.
- Applied thresholding and contour filtering to reduce noise.
- Highlighted detected moving objects using bounding boxes.
- Used this approach for basic video surveillance and activity detection.

**Key Concepts:**
- Background subtraction  
- Motion detection  
- Noise reduction  
- Contour analysis  

---

## Technologies Used
- Python  
- OpenCV (opencv-contrib-python)  
- NumPy 
  YOLO (Ultralytics)

---

## Applications
- Surveillance and security systems  
- Face recognition and access control  
- Object tracking and monitoring  
- Traffic and activity analysis  

---

## Notes
- Large datasets, trained models, and video files are excluded from this repository.
- All projects support both webcam and video file input.
- The implementations focus on clarity, real-time performance, and interview-oriented understanding.

---

## Author
**Farheen Banu**
