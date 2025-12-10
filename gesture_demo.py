import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def distance(a,b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

cap = cv2.VideoCapture(0)
with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        gesture = "No hand"
        if res.multi_hand_landmarks:
            for hand_landmarks in res.multi_hand_landmarks:
                lm = [(int(p.x*w), int(p.y*h)) for p in hand_landmarks.landmark]

                thumb_tip = lm[4]
                index_tip = lm[8]
                middle_tip = lm[12]
                ring_tip = lm[16]
                pinky_tip = lm[20]
                wrist = lm[0]

                avg_finger_dist = (distance(thumb_tip, wrist)+distance(index_tip, wrist)+distance(middle_tip, wrist)+distance(ring_tip, wrist)+distance(pinky_tip, wrist))/5

                if avg_finger_dist < 50:
                    gesture = "Fist"
                else:
                    spread = distance(index_tip, pinky_tip)
                    if spread > 150:
                        gesture = "Open Palm"
                    else:
                        if thumb_tip[1] < wrist[1] and distance(index_tip, thumb_tip) > 60:
                            gesture = "Thumbs Up"
                        else:
                            gesture = "Unknown"

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Gesture: {gesture}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Gesture Demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
