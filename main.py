import cv2
import mediapipe as mp
import pyautogui
import autopy
import numpy as np

# Webcam
cap = cv2.VideoCapture(0)

# Screen Size
screen_w, screen_h = pyautogui.size()

# MediaPipe Hands
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

frameR = 100
smoothening = 5

plocX, plocY = 0, 0
clocX, clocY = 0, 0
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    h, w, c = img.shape

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

            x1 = int(handLms.landmark[8].x * w)
            y1 = int(handLms.landmark[8].y * h)

            x2 = int(handLms.landmark[12].x * w)
            y2 = int(handLms.landmark[12].y * h)

            cv2.circle(img, (x1, y1), 10, (255, 0, 255), -1)
            cv2.circle(img, (x2, y2), 10, (0, 255, 0), -1)
            # Convert camera coordinates to screen coordinates
            screen_x = np.interp(x1, (frameR, w - frameR), (0, screen_w))
            screen_y = np.interp(y1, (frameR, h - frameR), (0, screen_h))

            # Smooth cursor movement
            clocX = plocX + (screen_x - plocX) / smoothening
            clocY = plocY + (screen_y - plocY) / smoothening

            # Move mouse
            autopy.mouse.move(clocX, clocY)

            plocX, plocY = clocX, clocY

            # Click when index and middle finger are close
            distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

            if distance < 40:
                pyautogui.click()
                cv2.circle(img, (x1, y1), 15, (0, 255, 255), -1)
                # Draw control area
    cv2.rectangle(img, (frameR, frameR), (w - frameR, h - frameR), (255, 0, 255), 2)

    cv2.imshow("Virtual Mouse", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()