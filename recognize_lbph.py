import cv2
import pickle
import numpy as np

model_path = "lbph_model.yml"
labels_path = "labels.pkl"

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

with open(labels_path, "rb") as f:
    label_ids = pickle.load(f)
# invert mapping
id_labels = {v:k for k,v in label_ids.items()}

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

    for (x,y,w,h) in faces:
        roi = gray[y:y+h, x:x+w]
        try:
            roi_resized = cv2.resize(roi, (200,200))
        except:
            continue
        label, conf = recognizer.predict(roi_resized)
        name = id_labels.get(label, "Unknown")
        # lower conf means better match for LBPH; show confidence
        text = f"{name} ({int(conf)})"
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("LBPH Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
