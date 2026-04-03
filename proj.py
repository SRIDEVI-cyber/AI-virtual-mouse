import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Screen size
screen_width, screen_height = pyautogui.size()

# Initialize camera
cap = cv2.VideoCapture(0)

# Mediapipe hands setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Smoothing variables
prev_x, prev_y = 0, 0
smoothening = 7

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get index finger tip (id 8)
            index_finger = hand_landmarks.landmark[8]
            thumb = hand_landmarks.landmark[4]

            h, w, _ = frame.shape
            x1, y1 = int(index_finger.x * w), int(index_finger.y * h)
            x2, y2 = int(thumb.x * w), int(thumb.y * h)

            # Convert to screen coordinates
            screen_x = np.interp(x1, (0, w), (0, screen_width))
            screen_y = np.interp(y1, (0, h), (0, screen_height))

            # Smooth movement
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Click detection (distance between thumb & index)
            distance = np.hypot(x2 - x1, y2 - y1)

            if distance < 30:
                pyautogui.click()
                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), cv2.FILLED)

    cv2.imshow("AI Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()