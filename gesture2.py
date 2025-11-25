import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# SETUP MEDIAPIPE HANDS MODULE
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# GET SCREEN SIZE
screen_width, screen_height = pyautogui.size()
cam_width, cam_height = 640, 480

# VIRTUAL KEYBOARD APPEARANCE
keys = [
    ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '<--'],
    ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p'],
    ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', 'Enter'],
    ['z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.', ' ']
]

# KEY SIZE AND POSITION SETTINGS
key_width = 40
key_height = 40
key_margin = 3
keyboard_x = 20   
keyboard_y = 250  

# CALCULATE TOTAL KEYBOARD WIDTH & HEIGHT
max_keys_in_row = max(len(row) for row in keys)
keyboard_width = (key_width + key_margin) * max_keys_in_row + key_margin
keyboard_height = (key_height + key_margin) * len(keys) + key_margin

# STORE TYPED TEXT
typed_text = ""
last_key_press_time = 0
key_press_delay = 0.5  # SECONDS BETWEEN KEY PRESSES

# START CAMERA
cap = cv2.VideoCapture(0)
cap.set(3, cam_width)
cap.set(4, cam_height)

def draw_keyboard(frame):
    """DRAW THE VIRTUAL KEYBOARD ON SCREEN"""
    for row_idx, row in enumerate(keys):
        # CENTER EACH ROW
        row_width = (key_width + key_margin) * len(row) + key_margin
        row_x = keyboard_x + (keyboard_width - row_width) // 2
        
        for col_idx, key in enumerate(row):
            x = row_x + col_idx * (key_width + key_margin)
            y = keyboard_y + row_idx * (key_height + key_margin)
            
            # DRAW KEY BACKGROUND
            cv2.rectangle(frame, (x, y), (x + key_width, y + key_height), (200, 200, 200), -1)
            cv2.rectangle(frame, (x, y), (x + key_width, y + key_height), (50, 50, 50), 2)
            
            # DRAW KEY TEXT (SMALLER FONT FOR LONGER LABELS)
            font_scale = 0.5 if len(key) > 3 else 0.6
            (text_width, text_height), _ = cv2.getTextSize(key, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            text_x = x + (key_width - text_width) // 2
            text_y = y + (key_height + text_height) // 2
            cv2.putText(frame, key, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1)

def is_point_in_key(x, y, key_row, key_col):
    """CHECK IF THE FINGER IS INSIDE A SPECIFIC KEY"""
    # FIND ROW POSITION AND CENTER IT
    row = keys[key_row]
    row_width = (key_width + key_margin) * len(row) + key_margin
    row_x = keyboard_x + (keyboard_width - row_width) // 2
    
    key_x = row_x + key_col * (key_width + key_margin)
    key_y = keyboard_y + key_row * (key_height + key_margin)
    return key_x <= x <= key_x + key_width and key_y <= y <= key_y + key_height

def process_key_press(key):
    """HANDLE WHAT HAPPENS WHEN A KEY IS PRESSED"""
    global typed_text, last_key_press_time
    
    current_time = time.time()
    if current_time - last_key_press_time < key_press_delay:
        return False
    
    if key == '<--':
        # DELETE LAST CHARACTER
        typed_text = typed_text[:-1]
        pyautogui.press('backspace')
    elif key == 'Enter':
        # ADD NEW LINE
        typed_text += '\n'
        pyautogui.press('enter')
    elif key == ' ':
        # ADD SPACE
        typed_text += ' '
        pyautogui.press('space')
    else:
        # NORMAL CHARACTER KEY
        typed_text += key
        pyautogui.press(key)
    
    last_key_press_time = current_time
    return True

# MAIN CAMERA LOOP
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    # FLIP IMAGE FOR MIRROR EFFECT
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # DETECT HAND LANDMARKS
    results = hands.process(rgb_frame)
    
    # DRAW THE KEYBOARD
    draw_keyboard(frame)
    
    # DRAW BOX ABOVE KEYBOARD TO SHOW TYPED TEXT
    preview_height = 50
    cv2.rectangle(frame, (keyboard_x, keyboard_y - preview_height - 10), 
                 (keyboard_x + keyboard_width, keyboard_y - 10), (200, 200, 200), -1)
    cv2.rectangle(frame, (keyboard_x, keyboard_y - preview_height - 10), 
                 (keyboard_x + keyboard_width, keyboard_y - 10), (50, 50, 50), 2)
    
    # SHOW ONLY RECENT TYPED TEXT (LIMIT LENGTH)
    max_chars_per_line = 30
    if len(typed_text) > max_chars_per_line:
        display_text = typed_text[-max_chars_per_line:]
    else:
        display_text = typed_text
        
    cv2.putText(frame, display_text, (keyboard_x + 5, keyboard_y - preview_height + 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # DRAW HAND CONNECTIONS
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # GET INDEX FINGER TIP COORDINATES
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            h, w, _ = frame.shape
            x, y = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            
            # DRAW GREEN DOT ON INDEX FINGER
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
            
            # CHECK IF FINGER IS TOUCHING ANY KEY
            for row_idx, row in enumerate(keys):
                for col_idx, key in enumerate(row):
                    if is_point_in_key(x, y, row_idx, col_idx):
                        # HIGHLIGHT THE KEY UNDER THE FINGER
                        row_width = (key_width + key_margin) * len(row) + key_margin
                        row_x = keyboard_x + (keyboard_width - row_width) // 2
                        key_x = row_x + col_idx * (key_width + key_margin)
                        key_y = keyboard_y + row_idx * (key_height + key_margin)
                        cv2.rectangle(frame, (key_x, key_y), (key_x + key_width, key_y + key_height), (0, 255, 0), 2)
                        
                        # GET THUMB TIP POSITION
                        thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                        thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
                        
                        # CHECK IF INDEX AND THUMB ARE CLOSE (PINCH)
                        distance = ((x - thumb_x) ** 2 + (y - thumb_y) ** 2) ** 0.5
                        if distance < 30:  # ADJUST IF NEEDED
                            if process_key_press(key):
                                # VISUAL FEEDBACK WHEN KEY IS PRESSED
                                cv2.rectangle(frame, (key_x, key_y), (key_x + key_width, key_y + key_height), (0, 0, 255), -1)
                                cv2.putText(frame, key, (key_x + (key_width - 10) // 2, key_y + (key_height + 10) // 2), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # SHOW BASIC INSTRUCTION ON SCREEN
    cv2.putText(frame, "PINCH THUMB AND INDEX FINGER TO TYPE", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # DISPLAY THE WINDOW
    cv2.imshow('Virtual Keyboard', frame)
    
    # PRESS 'Q' TO QUIT
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# RELEASE CAMERA AND CLOSE WINDOW
cap.release()
cv2.destroyAllWindows()
