# AI Traffic Observer

## 🎥 Project Demo
![Project Demo](demo.jpg)

## 📄 Description
A real-time computer vision application that detects, tracks, and counts vehicles in video feeds. This project utilizes **YOLOv8** for state-of-the-art object detection and implements a custom counting logic based on object tracking IDs.

**Key Features:**
* Real-time vehicle detection (Cars, Trucks, Buses).
* Object Tracking (BoT-SORT) to assign unique IDs to vehicles.
* Custom line-crossing logic to count vehicles accurately.

## 🛠️ Tech Stack
* **Language:** Python
* **Computer Vision:** OpenCV, Ultralytics YOLOv8
* **Tracking:** BoT-SORT

## 🚀 How to Run
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt