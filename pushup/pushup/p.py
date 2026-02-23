import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

pushup_count = 0
stage = None

cap = cv2.VideoCapture(0)
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break


        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark
            h, w, _ = image.shape

            shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
            elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
                     landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
            wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
                     landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h]
            hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
                   landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h]
            knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x * w,
                    landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y * h]

            elbow_angle = calculate_angle(shoulder, elbow, wrist)
            back_angle = calculate_angle(shoulder, hip, knee)

            cv2.putText(image, f'Elbow: {int(elbow_angle)}', (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(image, f'Back: {int(back_angle)}', (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            if elbow_angle < 90 and back_angle > 160:
                stage = "down"
            if stage == "down" and elbow_angle > 160 and back_angle > 160:
                stage = "up"
                pushup_count += 1

        except:
            pass

        cv2.putText(image, f'Push-ups: {pushup_count}', (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow('Gass Sikat', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()