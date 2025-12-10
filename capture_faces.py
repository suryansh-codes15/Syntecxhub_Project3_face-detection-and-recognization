import cv2
import os
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("-n", "--name", required=True, help="Name of person")
ap.add_argument("-o", "--output", default="dataset", help="Output dataset folder")
ap.add_argument("-c", "--count", type=int, default=60, help="Number of images to capture")
args = vars(ap.parse_args())

name = args["name"]
out = args["output"]
count = args["count"]

person_dir = os.path.join(out, name)
os.makedirs(person_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
print("Starting camera. Press SPACE to save an image. Press 'q' to quit early.")
idx = 0
while idx < count:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed.")
        break
    frame = cv2.flip(frame, 1)
    display = frame.copy()
    cv2.putText(display, f"Saved: {idx}/{count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    cv2.imshow("Capture - SPACE to save", display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        path = os.path.join(person_dir, f"{name}_{idx:03d}.jpg")
        cv2.imwrite(path, frame)
        print("Saved", path)
        idx += 1
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
