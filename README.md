# Face & Gesture Recognition (LBPH + MediaPipe)
## What
Simple project using OpenCV LBPH for face recognition (no dlib) and MediaPipe for hand gesture detection.

## Files
- capture_faces.py  : Capture images (press SPACE to save).
- train_lbph.py     : Train LBPH model on dataset/.
- recognize_lbph.py : Real-time recognition.
- gesture_demo.py   : MediaPipe hand gestures demo.
- requirements.txt

## Quick usage
1. Install dependencies:
   pip install -r requirements.txt

2. Capture dataset (example):
   python capture_faces.py -n "Alice" -c 60

3. Train model:
   python train_lbph.py

4. Run recognizer:
   python recognize_lbph.py

5. Run gesture demo:
   python gesture_demo.py

## Notes
- LBPH confidence: lower values are better matches.
- If webcam index 0 doesn't work, try changing `cv2.VideoCapture(0)` to another index.
- This project is made to be quick to run on Windows/Linux without dlib.
