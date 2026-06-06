import cv2
import mediapipe as mp
import numpy as np
import math
import time

import sys
import pygame # to play sounds

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import os

# clearing screen to get rid of TensorFlow info messages
def cls():
    try:
        os.system('cls' if os.name == 'nt' else 'clear') # windows vs mac/linux
    except Exception as e:
        print(f"Error clearing screen: {e}")

# ==========================
# Creating a custom sound
# ==========================
pygame.mixer.init(frequency=44100, size=-16, channels=1)

def playKey():
    duration = 0.15 
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    
    thump = np.sin(2 * np.pi * 100 * t)
    noise = np.random.uniform(-0.3, 0.3, len(t))
    combined = (thump * 0.7) + (noise * 0.3)
    envelope = np.exp(-15 * t / duration) 
    audio = (combined * envelope * 32767).astype(np.int16)
    
    sound = pygame.mixer.Sound(buffer=audio.tobytes())
    sound.play()
    return sound

# ==========================
# MediaPipe Setup
# ==========================

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5 # og was 0.7, change if required
)

detector = vision.HandLandmarker.create_from_options(options)

# ==========================
# Colours
# ==========================

RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)

# ==========================
# Button Class
# ==========================

class Button:
    def __init__(self, pos, text, size=[70, 70]):
        self.pos = [int(pos[0]), int(pos[1])]
        self.size = [int(size[0]), int(size[1])]
        self.text = text

# ==========================
# Keyboard Layout
# ==========================

keyboard_layout = [
    [("ESC", 1)],
    [("TAB", 1.5), ("Q", 1), ("W", 1), ("E", 1), ("R", 1), ("T", 1), ("Y", 1), ("U", 1), ("I", 1), ("O", 1), ("P", 1), ("BACK", 1.5)],
    [("CAPS", 1.7), ("A", 1), ("S", 1), ("D", 1), ("F", 1), ("G", 1), ("H", 1), ("J", 1), ("K", 1), ("L", 1)],
    [("SHIFT", 2.2), ("Z", 1), ("X", 1), ("C", 1), ("V", 1), ("B", 1), ("N", 1), ("M", 1), ("SHIFT", 2.2)],
    [("SPACE", 3)]
]

# shift_dictionary = {
#     '[':'{', ']':'}', '\\':'|',
#     ';':':', "'":'"',
#     ',':'<', '.':'>', '/':'?'
# }

buttonList = []

# making the keys appear in a 'justified' alignment

MARGIN = 50
WIDTH = 1280 - (2*MARGIN)
ROW_HEIGHT = 80
BUTTON_HEIGHT = 70
START_Y = 50 # Starting Y position for the first row

# calculate button positions based on layout
current_y = START_Y
for row in keyboard_layout:
    total_units = sum([w for _, w in row]) # total length of row
    unit_width = (WIDTH - ((len(row) - 1) * 10)) / total_units # width of each key

    start_x = MARGIN

    for text, w_mult in row:
        b_width = w_mult * unit_width
        buttonList.append(Button([start_x, current_y], text, [b_width, BUTTON_HEIGHT]))
        start_x += b_width + 10
    current_y += ROW_HEIGHT

keyboard_bottom = current_y

# ==========================
# Hand Connections
# ==========================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),    # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),    # Index
    (5, 9), (9, 10), (10, 11), (11, 12),# Middle
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
]

# ==========================
# Global State & Webcam Setup
# ==========================

finalText = ""
history = []
isCapsLocked = False
#isShift = False

cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

click_delay = 0
pinch_timer, prev_time, flash_timer = 0, 0, 0

# ==========================
# Drawing Functions
# ==========================

def get_pixel_landmarks(landmarks, w, h):
    # to convert normalized landmarks to pixel coordinates
    pixel_points = []
    for lm in landmarks:
        pixel_points.append((int(lm.x*w), int(lm.y*h)))
    return pixel_points

def draw_hand(img, pixel_points):
    # to draw the skeletal structure

    # connections = blue
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(img, pixel_points[start_idx], pixel_points[end_idx], BLUE, 2)

    # joints = red
    for pt in pixel_points:
        cv2.circle(img, pt, 5, RED, -1)

    # index and thumb tips for interaction logic
    index_tip = pixel_points[8]
    thumb_tip = pixel_points[4]
    cv2.circle(img, index_tip, 12, WHITE, thickness=2)
    cv2.circle(img, thumb_tip, 12, WHITE, thickness=2)

    return index_tip, thumb_tip

# ==========================
# Main Loop
# ==========================
cls()

with detector:
    #cap = cv2.VideoCapture(0)
    print("Starting webcam feed...")

    while cap.isOpened():

        success, img = cap.read()
        if not success:
            break

        img = cv2.resize(img, (1280, 720))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_timestamp_ms = int(time.time() * 1000)

        results = detector.detect_for_video(mp_image, frame_timestamp_ms)

        # ======================
        # Draw Keyboard
        # ======================

        for button in buttonList:
            x1 = int(button.pos[0])
            y1 = int(button.pos[1])
            x2 = int(button.pos[0] + button.size[0])
            y2 = int(button.pos[1] + button.size[1])

            # pt1 = (x1, y1)
            # pt2 = (x2, y2)

            # Color logic
            text_color = WHITE
            if button.text == "CAPS" and isCapsLocked:
                color = GREEN
                text_color = BLACK
            else:
                color = MAGENTA

            # Draw the rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, cv2.FILLED)

            # Draw the text
            font_scale = 1.5 if button.text == "SPACE" else 1.0
            text_size = cv2.getTextSize(button.text, cv2.FONT_HERSHEY_PLAIN, 1.5, 2)[0]
            text_x = x1 + (int(button.size[0]) - text_size[0]) // 2
            text_y = y1 + (int(button.size[1]) + text_size[1]) // 2
            cv2.putText(
                img,
                button.text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_PLAIN,
                font_scale,
                text_color,
                2
            )

        # ======================
        # Draw hand skeletal structure
        # ======================

        if results.hand_landmarks:
            h, w, _ = img.shape
            pixel_points = get_pixel_landmarks(results.hand_landmarks[0], w, h)
            index_tip = pixel_points[8]
            thumb_tip = pixel_points[4]

            #hand_landmarks = results.hand_landmarks[0]
            #pixel_points = get_pixel_landmarks(hand_landmarks, w, h)

            distance = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])

            # checking if finger is hovering a button
            for button in buttonList:
                bx, by = button.pos
                bw, bh = button.size
                
                if bx < index_tip[0] < bx + bw and by < index_tip[1] < by + bh:

                    # Highlight hovered button (cyan)
                    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), CYAN, cv2.FILLED)

                    # print(f"Hovering over: {button.text}")
                    # print(button.pos, button.size)
                    # print(index_tip, thumb_tip)

                    # highlight button text (black)
                    cv2.putText(img, button.text, (bx+10, by+45),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.5, BLACK, 2
                            )

                    # Check if thumb and index are pinching (clicking)
                    if distance < 35:
                        pinch_timer += 1
                    else:
                        pinch_timer = 0

                    if pinch_timer > 25 and click_delay == 0:

                        if button.text not in ["CAPS", "BACK", "SHIFT", "ESC"]:
                            history.append(button.text)
                        
                        # play a sound on selecting a key
                        keyPress = playKey()
                        time.sleep(1)

                        # highlight pinched button (green)
                        cv2.rectangle(img, (bx, by), (bx+bw, by+bh),
                                GREEN,
                                cv2.FILLED
                            )

                        # highlight text (black)
                        cv2.putText(img, button.text, (bx+10, by+45),
                                cv2.FONT_HERSHEY_PLAIN,
                                1.5, BLACK, 2
                            )

                        last_keystroke = history

                        # Key Actions

                        # button = ESC: quit
                        if button.text == "ESC":
                            #if pinch_timer > 50: # higher timer to avoid accidental exits
                            sys.exit(0)

                        # button is a special character
                        if button.text == "SPACE":
                            finalText += " "

                        elif button.text == "BACK":
                            if history:
                                last_keystroke = history.pop()
                                del_space = 4 if last_keystroke == "TAB" else 1
                                if len(finalText) >= del_space:
                                    finalText = finalText[:-del_space]
                            elif len(finalText) > 0:
                                finalText = finalText[:-1]
                            else:
                                finalText = finalText

                        elif button.text == "TAB":
                            finalText += " "*4
                        
                        elif button.text == "CAPS":
                            isCapsLocked = not isCapsLocked

                        # TODO: replace placeholder with actual shift features
                        elif button.text == "SHIFT":
                            finalText += "$"

                        # button is a letter
                        else:
                            finalText += button.text.lower() if not isCapsLocked else button.text            

                        # reset
                        pinch_timer = 0
                        click_delay = 15

                        # flash effect when selecting a key
                        if flash_timer > 0:
                            cv2.rectangle(img, (bx, by), (bx+bw, by+bh), GREEN, cv2.FILLED)
                            flash_timer -=1
            
            if flash_timer > 0:
                cv2.rectangle(img, (bx, by), (bx + bw, by + bh), GREEN, cv2.FILLED)
                flash_timer -=1

            draw_hand(img, pixel_points)

        if click_delay > 0: click_delay -= 1

        # ======================
        # Output Text Box
        # ======================

        text_box_y = keyboard_bottom + 80

        # draw output text box below the keyboard
        cv2.rectangle(
            img, (50, text_box_y), (1230, text_box_y+90),
            (175,0,175),
            cv2.FILLED
        )

        # to show a blinking cursor on the textbox
        display_text = finalText + '|' if (time.time()%1 > 0.5) else finalText

        cv2.putText(
            img, display_text, (60,text_box_y+60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            WHITE,
            3
        )

        # ======================
        # Instructions
        # ======================

        cv2.putText(
            img,
            "Pinch Thumb + Index Finger to Click, Press [ESC] to quit.",
            (50, text_box_y+130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            YELLOW,
            2
        )

        #fps
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        if fps <10:
            fps_color = RED
        elif fps <20:
            fps_color = YELLOW
        else: fps_color = GREEN

        cv2.putText(img, f"FPS: {int(fps)}", (1100, 50), cv2.FONT_HERSHEY_PLAIN, 2, fps_color, 2)

        cv2.imshow("Virtual Keyboard", img)

        if cv2.waitKey(1) & 0xFF == 27: break # Exit on ESC key

    cap.release()
    cv2.destroyAllWindows() 

