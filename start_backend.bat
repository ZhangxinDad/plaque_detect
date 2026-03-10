@echo off
echo 启动图像处理应用后端服务...
echo.

call .venv\Scripts\activate.bat
cd backend
python app.py

pause 