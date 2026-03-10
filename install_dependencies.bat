@echo off
echo 安装图像处理应用依赖...
echo.

echo 安装Python后端依赖...
pip install -r requirements.txt

echo.
echo 安装Node.js前端依赖...
cd frontend
npm install
cd ..

echo.
echo 依赖安装完成！
pause 