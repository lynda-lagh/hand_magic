import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from collections import deque

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Screen dimensions
screen_w, screen_h = pyautogui.size()

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

# Smoothing and cursor movement parameters
smoothening = 3  # Reduced for more responsive movement
ploc_x, ploc_y = 0, 0  # Previous location
cloc_x, cloc_y = 0, 0  # Current location

# Cursor movement scaling (increase for more movement)
movement_scale = 1.5

# Double tap detection
last_tap_time = 0
double_tap_threshold = 0.5  # seconds
last_click_time = 0
click_cooldown = 0.5  # seconds between clicks

# For smoothing cursor movement
pos_buffer = deque(maxlen=5)  # Stores recent positions

# Frame reduction (to focus on the center of the frame)
frame_reduction = 100

# FPS calculation
p_time = 0

# Click state
clicked = False

while True:
    # 1. Get the frame from the webcam
    success, img = cap.read()
    if not success:
        print("Failed to get frame from camera")
        break
    
    # 2. Flip the image for mirror effect
    img = cv2.flip(img, 1)
    
    # 3. Get the dimensions of the frame
    img_h, img_w, _ = img.shape
    
    # 4. Convert the BGR image to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 5. Process the image and detect hands
    results = hands.process(img_rgb)
    
    # 6. Draw hand landmarks and process cursor movement
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks
            mp_draw.draw_landmarks(
                img, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )
            
            # Get landmarks
            landmarks = hand_landmarks.landmark
            
            # Get the index finger tip (landmark 8) and MCP (knuckle) for better control
            index_tip = landmarks[8]
            index_mcp = landmarks[5]  # MCP joint of index finger
            
            # Convert coordinates to pixel values
            x = int(index_tip.x * img_w)
            y = int(index_tip.y * img_h)
            
            # Draw a circle at the index finger tip
            cv2.circle(img, (x, y), 15, (255, 0, 255), cv2.FILLED)
            
            # 7. Move the mouse with better control
            # Map the coordinates to screen size with a smaller deadzone
            x3 = np.interp(x, (frame_reduction, img_w - frame_reduction), (0, screen_w))
            y3 = np.interp(y, (frame_reduction, img_h - frame_reduction), (0, screen_h))
            
            # Calculate movement vector (using MCP to tip for direction)
            dx = (x3 - ploc_x) * movement_scale
            dy = (y3 - ploc_y) * movement_scale
            
            # Smooth the movement with weighted averaging
            cloc_x = ploc_x + dx / smoothening
            cloc_y = ploc_y + dy / smoothening
            
            # Store current position for smoothing
            pos_buffer.append((cloc_x, cloc_y))
            
            # Calculate average position for smoother movement
            if len(pos_buffer) > 0:
                avg_x = sum(p[0] for p in pos_buffer) / len(pos_buffer)
                avg_y = sum(p[1] for p in pos_buffer) / len(pos_buffer)
                
                # Move the mouse to the smoothed position
                try:
                    pyautogui.moveTo(screen_w - avg_x, avg_y, _pause=False)
                    ploc_x, ploc_y = avg_x, avg_y
                except Exception as e:
                    print(f"Error moving mouse: {e}")
            
            # 8. Double tap detection for click
            thumb_tip = landmarks[4]
            thumb_x = int(thumb_tip.x * img_w)
            thumb_y = int(thumb_tip.y * img_h)
            
            # Draw a line between index and thumb
            cv2.line(img, (x, y), (thumb_x, thumb_y), (255, 0, 0), 3)
            
            # Calculate distance between index and thumb
            distance = ((x - thumb_x) ** 2 + (y - thumb_y) ** 2) ** 0.5
            
            current_time = time.time()
            
            # Check for tap (finger and thumb close together)
            if distance < 40:
                cv2.circle(img, (x, y), 20, (0, 255, 0), 2)  # Visual feedback
                
                # Check for double tap
                if current_time - last_tap_time < double_tap_threshold:
                    if current_time - last_click_time > click_cooldown:
                        pyautogui.click()
                        last_click_time = current_time
                        cv2.circle(img, (x, y), 25, (0, 255, 0), cv2.FILLED)  # Visual feedback for click
                
                last_tap_time = current_time
    
    # 9. Calculate FPS
    c_time = time.time()
    fps = 1 / (c_time - p_time)
    p_time = c_time
    
    # 10. Display FPS
    cv2.putText(
        img, 
        f'FPS: {int(fps)}', 
        (20, 50), 
        cv2.FONT_HERSHEY_PLAIN, 
        3, 
        (255, 0, 0), 
        3
    )
    
    # 11. Display the image
    cv2.imshow("Hand Controller", img)
    
    # 12. Exit on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
