@echo off
title Emotion Detector
color 0A
echo.
echo  ╔══════════════════════════════════════╗
echo  ║   Real-Time Emotion Detector v2.0   ║
echo  ╚══════════════════════════════════════╝
echo.

REM Activate virtual environment
call emotion_env\Scripts\activate

REM Fix protobuf issue silently
pip install protobuf==3.20.3 -q --quiet

REM Run the detector
echo  Starting webcam detector...
echo  Press Q to quit, S to save screenshot
echo.
python src\detect_emotions_final.py %*

echo.
echo  Detector closed.
pause
