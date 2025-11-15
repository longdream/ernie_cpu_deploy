#!/bin/bash

echo "===================================="
echo "ERNIE 4.5 CPU 部署 - API 服务启动"
echo "===================================="
echo

echo "[1/2] 检查环境..."
if ! command -v python3 &> /dev/null
then
    echo "[错误] 未找到 Python，请先安装 Python 3.8+"
    exit 1
fi
echo "[✓] Python 环境正常"
echo

echo "[2/2] 启动 API 服务..."
echo "服务地址: http://localhost:5012"
echo "按 Ctrl+C 停止服务"
echo

python3 api_server.py

