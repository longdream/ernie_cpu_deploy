@echo off
chcp 65001 >nul
echo ====================================
echo ERNIE 4.5 CPU 部署 - API 服务启动
echo ====================================
echo.

echo [1/2] 检查环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)
echo [✓] Python 环境正常
echo.

echo [2/2] 启动 API 服务...
echo 服务地址: http://localhost:5012
echo 按 Ctrl+C 停止服务
echo.

python api_server.py

pause

