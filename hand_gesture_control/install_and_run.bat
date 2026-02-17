@echo off
echo Installing required packages...
pip install -r requirements.txt
echo.
echo Starting Hand Gesture Controller...
python hand_controller.py
pause
