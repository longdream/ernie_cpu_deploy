#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试OpenAI兼容API接口
"""

import requests
import json

BASE_URL = "http://localhost:5012"

def test_health():
    """测试健康检查"""
    print("\n" + "="*70)
    print("测试1: 健康检查")
    print("="*70)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    
    return response.status_code == 200


def test_list_models():
    """测试列出模型"""
    print("\n" + "="*70)
    print("测试2: 列出模型")
    print("="*70)
    
    response = requests.get(f"{BASE_URL}/v1/models")
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    
    return response.status_code == 200


def test_chat_completion():
    """测试聊天补全"""
    print("\n" + "="*70)
    print("测试3: 聊天补全（非流式）")
    print("="*70)
    
    payload = {
        "model": "ernie-4.5-chat",
        "messages": [
            {"role": "user", "content": "游戏胜利：8分"}
        ],
        "max_tokens": 35,
        "temperature": 0.45,
        "top_p": 0.85,
        "stream": False
    }
    
    print(f"请求: {json.dumps(payload, indent=2, ensure_ascii=False)}")
    
    response = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"\n状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    
    if response.status_code == 200:
        content = response.json()['choices'][0]['message']['content']
        print(f"\n生成内容: {content}")
    
    return response.status_code == 200


def test_chat_completion_stream():
    """测试聊天补全（流式）"""
    print("\n" + "="*70)
    print("测试4: 聊天补全（流式）")
    print("="*70)
    
    payload = {
        "model": "ernie-4.5-chat",
        "messages": [
            {"role": "user", "content": "游戏中：憋笑"}
        ],
        "max_tokens": 35,
        "temperature": 0.45,
        "top_p": 0.85,
        "stream": True
    }
    
    print(f"请求: {json.dumps(payload, indent=2, ensure_ascii=False)}")
    
    response = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        stream=True
    )
    
    print(f"\n状态码: {response.status_code}")
    print(f"流式响应:")
    
    full_content = ""
    for line in response.iter_lines():
        if line:
            line_text = line.decode('utf-8')
            if line_text.startswith('data: '):
                data_text = line_text[6:]
                if data_text == '[DONE]':
                    print("\n[流式传输完成]")
                    break
                try:
                    data = json.loads(data_text)
                    if 'choices' in data and len(data['choices']) > 0:
                        delta = data['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        if content:
                            print(content, end='', flush=True)
                            full_content += content
                except json.JSONDecodeError:
                    pass
    
    print(f"\n\n完整内容: {full_content}")
    
    return response.status_code == 200


def test_completion():
    """测试文本补全"""
    print("\n" + "="*70)
    print("测试5: 文本补全")
    print("="*70)
    
    payload = {
        "model": "ernie-4.5-chat",
        "prompt": "游戏失败：3分",
        "max_tokens": 35,
        "temperature": 0.45,
        "top_p": 0.85
    }
    
    print(f"请求: {json.dumps(payload, indent=2, ensure_ascii=False)}")
    
    response = requests.post(
        f"{BASE_URL}/v1/completions",
        json=payload,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"\n状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    
    if response.status_code == 200:
        text = response.json()['choices'][0]['text']
        print(f"\n生成内容: {text}")
    
    return response.status_code == 200


def main():
    """运行所有测试"""
    print("="*70)
    print("ERNIE 4.5 API 接口测试")
    print("="*70)
    print(f"\n服务地址: {BASE_URL}")
    print("\n请确保API服务已启动: python api_server.py")
    
    input("\n按Enter键开始测试...")
    
    results = []
    
    # 运行测试
    results.append(("健康检查", test_health()))
    results.append(("列出模型", test_list_models()))
    results.append(("聊天补全", test_chat_completion()))
    results.append(("流式聊天", test_chat_completion_stream()))
    results.append(("文本补全", test_completion()))
    
    # 汇总结果
    print("\n" + "="*70)
    print("测试结果汇总")
    print("="*70)
    
    for name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{name:20s} {status}")
    
    passed = sum(1 for _, s in results if s)
    total = len(results)
    
    print(f"\n通过: {passed}/{total}")
    
    if passed == total:
        print("\n✓ 所有测试通过！")
    else:
        print(f"\n⚠ {total - passed} 个测试失败")


if __name__ == '__main__':
    try:
        main()
    except requests.exceptions.ConnectionError:
        print("\n✗ 无法连接到API服务")
        print("请先启动服务: python api_server.py")
    except KeyboardInterrupt:
        print("\n\n测试已取消")

