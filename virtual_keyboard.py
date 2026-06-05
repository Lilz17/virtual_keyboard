import cv2
import mediapipe as mp
import numpy as np
import math

# ==========================
# Button Class
# ==========================

class Button:
    def __init__(self, pos, text, size=[70, 70]):
        self.pos = pos
        self.size = size
        self.text = text


# ==========================
# Keyboard Layout
# ==========================

keys = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M"]
]

buttonList = []

for i in range(len(keys)):
    for j, key in enumerate(keys[i]):
        buttonList.append(
            Button(
                [80*j + 50, 80*i + 50],
                key
            )
        )

# Space Button
buttonList.append(Button([150, 320], "SPACE", [400, 70]))

# Backspace Button
buttonList.append(Button([580, 320], "BACK", [180, 70]))

# ==========================
# MediaPipe Hand Detection
# ==========================

mpHands = mp.solutions.hands

hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mpDraw = mp.solutions.drawing_utils

# ==========================
# Webcam
# ==========================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

finalText = ""

click_delay = 0

# ==========================
# Main Loop
# ==========================

while True:

    success, img = cap.read()
    
    img = cv2.resize(img, (1280, 720))

    if not success:
        break

    #img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    lmList = []

    if result.multi_hand_landmarks:

        for handLms in result.multi_hand_landmarks:

            h, w, c = img.shape

            for id, lm in enumerate(handLms.landmark):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append((cx, cy))

            mpDraw.draw_landmarks(
                img,
                handLms,
                mpHands.HAND_CONNECTIONS
            )

    # ======================
    # Draw Keyboard
    # ======================

    for button in buttonList:

        x, y = button.pos
        w, h = button.size

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (255, 0, 255),
            cv2.FILLED
        )

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (255,255,255),
            3
        )

        font_scale = 1

        if button.text == "SPACE":
            font_scale = 1.5

        cv2.putText(
            img,
            button.text,
            (x+10, y+45),
            cv2.FONT_HERSHEY_PLAIN,
            font_scale,
            (255,255,255),
            2
        )

    # ======================
    # Hand Interaction
    # ======================

    if len(lmList) != 0:

        # Index Finger Tip
        x1, y1 = lmList[8]

        # Thumb Tip
        x2, y2 = lmList[4]

        cv2.circle(img, (x1,y1), 12, (0,255,0), cv2.FILLED)

        for button in buttonList:

            bx, by = button.pos
            bw, bh = button.size

            # Hover Effect
            if bx < x1 < bx+bw and by < y1 < by+bh:

                cv2.rectangle(
                    img,
                    (bx, by),
                    (bx+bw, by+bh),
                    (0,255,0),
                    cv2.FILLED
                )

                cv2.putText(
                    img,
                    button.text,
                    (bx+10, by+45),
                    cv2.FONT_HERSHEY_PLAIN,
                    1.5,
                    (255,255,255),
                    2
                )

                # Distance Thumb ↔ Index
                distance = math.hypot(x2-x1, y2-y1)

                if distance < 35 and click_delay == 0:

                    cv2.rectangle(
                        img,
                        (bx, by),
                        (bx+bw, by+bh),
                        (0,0,255),
                        cv2.FILLED
                    )

                    # Key Action
                    if button.text == "SPACE":
                        finalText += " "

                    elif button.text == "BACK":

                        if len(finalText) > 0:
                            finalText = finalText[:-1]

                    else:
                        finalText += button.text

                    click_delay = 15

    # ======================
    # Delay
    # ======================

    if click_delay > 0:
        click_delay -= 1

    # ======================
    # Output Text Box
    # ======================

    cv2.rectangle(
        img,
        (50, 430),
        (1150, 520),
        (175,0,175),
        cv2.FILLED
    )

    cv2.putText(
        img,
        finalText,
        (60,490),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255,255,255),
        3
    )

    # Instructions

    cv2.putText(
        img,
        "Pinch Thumb + Index Finger to Click",
        (50, 560),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,255),
        2
    )

    cv2.imshow("Virtual Keyboard", img)

    key = cv2.waitKey(1)

    if key == 27:
        break

# ==========================
# Release Resources
# ==========================

cap.release()
cv2.destroyAllWindows()