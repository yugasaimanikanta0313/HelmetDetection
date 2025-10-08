@echo off
echo Starting Helmet and License Plate Detection...
echo.
echo A window will open showing real-time detection
echo Press 'Q' in the video window to stop processing
echo.

.venv\Scripts\python.exe newmain.py

echo.
echo Processing complete!
echo Output video saved as: newmain_output.mp4
pause
