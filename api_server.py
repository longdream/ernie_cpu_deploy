#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERNIE 4.5 OpenAI兼容API服务
端口: 5012
"""

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import json
import time
import uuid
from datetime import datetime
from ernie_inference import load_model, generate_text
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 全局模型变量
MODEL = None
TOKENIZER = None
CONFIG = None
MODEL_NAME = "ernie-4.5-chat"

def initialize_model():
    """初始化模型"""
    global MODEL, TOKENIZER, CONFIG
    
    logger.info("正在加载ERNIE 4.5模型...")
    try:
        MODEL, TOKENIZER, CONFIG = load_model("ernie_model")
        logger.info("✓ 模型加载成功")
        return True
    except Exception as e:
        logger.error(f"✗ 模型加载失败: {e}")
        return False


@app.route('/v1/models', methods=['GET'])
def list_models():
    """列出可用模型 - OpenAI兼容"""
    return jsonify({
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "ernie",
                "permission": [],
                "root": MODEL_NAME,
                "parent": None,
            }
        ]
    })


@app.route('/v1/chat/completions', methods=['POST'])
def chat_completions():
    """聊天补全接口 - OpenAI兼容"""
    try:
        data = request.json
        
        # 解析参数
        messages = data.get('messages', [])
        model = data.get('model', MODEL_NAME)
        max_tokens = data.get('max_tokens', 35)
        temperature = data.get('temperature', 0.45)
        top_p = data.get('top_p', 0.85)
        stream = data.get('stream', False)
        n = data.get('n', 1)
        
        # 构建完整prompt（支持system prompt）
        system_prompt = ""
        user_message = ""
        
        for msg in messages:
            role = msg.get('role', '')
            content = msg.get('content', '')
            
            if role == 'system':
                system_prompt = content
            elif role == 'user':
                user_message = content  # 使用最后一条用户消息
        
        if not user_message:
            return jsonify({
                "error": {
                    "message": "No user message found",
                    "type": "invalid_request_error",
                    "code": "invalid_messages"
                }
            }), 400
        
        # 组合prompt
        # 注意：模型微调时使用的格式是 "instruction: input"
        # 例如："游戏胜利：8分"
        if system_prompt:
            # 如果有system prompt，作为额外的上下文
            full_prompt = f"{system_prompt}\n\n{user_message}"
            logger.info(f"收到请求 [System: {system_prompt[:30]}...] [User: {user_message[:30]}...]")
        else:
            full_prompt = user_message
            logger.info(f"收到请求: {user_message[:50]}...")
        
        # 生成回复
        try:
            response_text = generate_text(
                MODEL, TOKENIZER, CONFIG,
                prompt=full_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=40,
                repetition_penalty=3.0,
                use_chat_format=True
            )
            
            logger.info(f"生成回复: {response_text}")
            
        except Exception as e:
            logger.error(f"生成失败: {e}")
            return jsonify({
                "error": {
                    "message": str(e),
                    "type": "server_error",
                    "code": "generation_error"
                }
            }), 500
        
        # 构造响应
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        created_time = int(time.time())
        
        if stream:
            # 流式响应
            def generate_stream():
                # 开始chunk
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None
                    }]
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                
                # 内容chunk
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": response_text},
                        "finish_reason": None
                    }]
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                
                # 结束chunk
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            
            return Response(generate_stream(), mimetype='text/event-stream')
        
        else:
            # 非流式响应
            response = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created_time,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": len(user_message),
                    "completion_tokens": len(response_text),
                    "total_tokens": len(user_message) + len(response_text)
                }
            }
            
            return jsonify(response)
    
    except Exception as e:
        logger.error(f"请求处理失败: {e}", exc_info=True)
        return jsonify({
            "error": {
                "message": str(e),
                "type": "server_error",
                "code": "internal_error"
            }
        }), 500


@app.route('/v1/completions', methods=['POST'])
def completions():
    """文本补全接口 - OpenAI兼容"""
    try:
        data = request.json
        
        # 解析参数
        prompt = data.get('prompt', '')
        model = data.get('model', MODEL_NAME)
        max_tokens = data.get('max_tokens', 35)
        temperature = data.get('temperature', 0.45)
        top_p = data.get('top_p', 0.85)
        stream = data.get('stream', False)
        
        if not prompt:
            return jsonify({
                "error": {
                    "message": "Prompt is required",
                    "type": "invalid_request_error",
                    "code": "invalid_prompt"
                }
            }), 400
        
        logger.info(f"收到补全请求: {prompt[:50]}...")
        
        # 生成回复
        try:
            response_text = generate_text(
                MODEL, TOKENIZER, CONFIG,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=40,
                repetition_penalty=3.0,
                use_chat_format=False  # 补全接口不使用chat格式
            )
            
            logger.info(f"生成补全: {response_text}")
            
        except Exception as e:
            logger.error(f"生成失败: {e}")
            return jsonify({
                "error": {
                    "message": str(e),
                    "type": "server_error",
                    "code": "generation_error"
                }
            }), 500
        
        # 构造响应
        completion_id = f"cmpl-{uuid.uuid4().hex[:8]}"
        created_time = int(time.time())
        
        response = {
            "id": completion_id,
            "object": "text_completion",
            "created": created_time,
            "model": model,
            "choices": [{
                "text": response_text,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(response_text),
                "total_tokens": len(prompt) + len(response_text)
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"请求处理失败: {e}", exc_info=True)
        return jsonify({
            "error": {
                "message": str(e),
                "type": "server_error",
                "code": "internal_error"
            }
        }), 500


@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/', methods=['GET'])
def index():
    """首页"""
    return jsonify({
        "message": "ERNIE 4.5 OpenAI Compatible API Server",
        "version": "1.0.0",
        "endpoints": {
            "models": "/v1/models",
            "chat": "/v1/chat/completions",
            "completions": "/v1/completions",
            "health": "/health"
        },
        "docs": "https://platform.openai.com/docs/api-reference"
    })


def main():
    """启动服务"""
    print("="*70)
    print("ERNIE 4.5 OpenAI兼容API服务")
    print("="*70)
    
    # 初始化模型
    if not initialize_model():
        print("\n✗ 模型加载失败，服务无法启动")
        return
    
    print("\n" + "="*70)
    print("服务信息")
    print("="*70)
    print(f"端口: 5012")
    print(f"模型: {MODEL_NAME}")
    print(f"\n可用接口:")
    print(f"  - GET  http://localhost:5012/")
    print(f"  - GET  http://localhost:5012/health")
    print(f"  - GET  http://localhost:5012/v1/models")
    print(f"  - POST http://localhost:5012/v1/chat/completions")
    print(f"  - POST http://localhost:5012/v1/completions")
    
    print("\n" + "="*70)
    print("启动服务...")
    print("="*70)
    
    # 启动Flask服务
    app.run(
        host='0.0.0.0',
        port=5012,
        debug=False,
        threaded=True
    )


if __name__ == '__main__':
    main()

