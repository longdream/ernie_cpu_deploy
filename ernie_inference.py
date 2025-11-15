#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ERNIE 4.5 CPU推理脚本
支持单次推理和对话模式
"""

import os
import sys
import io
import json
import argparse
from pathlib import Path

# 设置输出编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def load_model(model_path):
    """加载模型和tokenizer"""
    import torch
    from sentencepiece import SentencePieceProcessor
    from transformer_layers import ErnieForCausalLM
    from safetensors import safe_open
    
    model_path = Path(model_path)
    
    # 1. 加载tokenizer
    print("\n[1/3] 加载tokenizer...")
    sp = SentencePieceProcessor()
    sp.load(str(model_path / "tokenizer.model"))
    print(f"  ✓ 词汇表大小: {sp.vocab_size()}")
    
    # 2. 加载配置
    print("\n[2/3] 加载配置...")
    with open(model_path / "config.json", 'r', encoding='utf-8') as f:
        config = json.load(f)
    print(f"  ✓ 模型: {config['architectures'][0]}")
    print(f"  ✓ 层数: {config['num_hidden_layers']}")
    
    # 3. 创建并加载模型
    print("\n[3/3] 加载模型权重...")
    model = ErnieForCausalLM(config)
    model.eval()
    model = model.float()
    
    # 加载权重
    model_file = model_path / "model-00001-of-00001.safetensors"
    with safe_open(model_file, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        
        if "ernie.embed_tokens.weight" in keys:
            model.model.embed_tokens.weight.data = f.get_tensor("ernie.embed_tokens.weight").float()
        if "lm_head.weight" in keys:
            model.lm_head.weight.data = f.get_tensor("lm_head.weight").float()
        
        for layer_idx in range(config['num_hidden_layers']):
            prefix = f"ernie.layers.{layer_idx}"
            
            if f"{prefix}.input_layernorm.weight" in keys:
                model.model.layers[layer_idx].input_layernorm.weight.data = \
                    f.get_tensor(f"{prefix}.input_layernorm.weight").float()
            if f"{prefix}.post_attention_layernorm.weight" in keys:
                model.model.layers[layer_idx].post_attention_layernorm.weight.data = \
                    f.get_tensor(f"{prefix}.post_attention_layernorm.weight").float()
            
            if f"{prefix}.self_attn.qkv_proj.weight" in keys:
                qkv_weight = f.get_tensor(f"{prefix}.self_attn.qkv_proj.weight")
                q_weight = qkv_weight[:, :2048].t().contiguous().float()
                k_weight = qkv_weight[:, 2048:2304].t().contiguous().float()
                v_weight = qkv_weight[:, 2304:].t().contiguous().float()
                model.model.layers[layer_idx].self_attn.q_proj.weight.data = q_weight
                model.model.layers[layer_idx].self_attn.k_proj.weight.data = k_weight
                model.model.layers[layer_idx].self_attn.v_proj.weight.data = v_weight
            
            if f"{prefix}.self_attn.o_proj.weight" in keys:
                o_weight = f.get_tensor(f"{prefix}.self_attn.o_proj.weight")
                model.model.layers[layer_idx].self_attn.o_proj.weight.data = o_weight.t().contiguous().float()
            
            if f"{prefix}.mlp.up_gate_proj.weight" in keys:
                gate_up_weight = f.get_tensor(f"{prefix}.mlp.up_gate_proj.weight")
                gate_weight = gate_up_weight[:, :3072].t().contiguous().float()
                up_weight = gate_up_weight[:, 3072:].t().contiguous().float()
                model.model.layers[layer_idx].mlp.gate_proj.weight.data = gate_weight
                model.model.layers[layer_idx].mlp.up_proj.weight.data = up_weight
            
            if f"{prefix}.mlp.down_proj.weight" in keys:
                down_weight = f.get_tensor(f"{prefix}.mlp.down_proj.weight")
                model.model.layers[layer_idx].mlp.down_proj.weight.data = down_weight.t().contiguous().float()
        
        if "ernie.norm.weight" in keys:
            model.model.norm.weight.data = f.get_tensor("ernie.norm.weight").float()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ 模型加载完成 ({total_params/1e9:.2f}B参数)")
    
    return model, sp, config


def generate_text(model, tokenizer, config, prompt, max_tokens=35, temperature=0.45, top_p=0.85, top_k=40, repetition_penalty=3.0, use_chat_format=True):
    """
    生成文本 - 针对ERNIE 4.5基座优化
    
    参数说明:
    - max_tokens: 35 (适中长度，避免过长)
    - temperature: 0.45 (降低随机性，输出更稳定)
    - top_p: 0.85 (更保守的采样)
    - top_k: 40 (限制候选词)
    - repetition_penalty: 3.0 (强重复惩罚)
    """
    import torch
    import re
    
    # 如果使用chat格式，添加特殊tokens
    if use_chat_format:
        cls_token = "<|begin_of_sentence|>"
        formatted_prompt = f"{cls_token}User: {prompt}\nAssistant: "
    else:
        formatted_prompt = prompt
    
    # 编码
    input_ids = tokenizer.encode(formatted_prompt, out_type=int)
    input_tensor = torch.tensor([input_ids], dtype=torch.long)
    
    # 生成
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_tensor,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            eos_token_id=config.get('eos_token_id', 2),
            pad_token_id=config.get('pad_token_id', 0),
            repetition_penalty=repetition_penalty
        )
    
    # 解码
    output_ids = output_ids[0].tolist()
    new_tokens = output_ids[len(input_ids):]
    new_text = tokenizer.decode(new_tokens)
    
    # 后处理：清理输出
    new_text = post_process_output(new_text)
    
    return new_text


def post_process_output(text, min_length=15):
    """
    后处理输出文本
    1. 清理乱码
    2. 去除非法字符
    3. 智能截断到完整句子
    """
    import re
    
    # 1. 清理UTF-8乱码
    text = text.encode('utf-8', errors='ignore').decode('utf-8')
    
    # 2. 去除非法字符，保留中文、英文、数字、常用标点
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）《》~～\s]', '', text)
    
    # 3. 去除多余空格
    text = ' '.join(text.split())
    
    # 4. 如果太短，直接返回
    if len(text) < min_length:
        return text.strip()
    
    # 5. 智能截断：找到最后一个自然结束点
    # 优先级：句号 > 感叹号/问号 > 语气词（呀/啦/呢/哦/嘛）
    end_markers = [
        ('。', 1),
        ('！', 1),
        ('？', 1),
        ('~', 1),
        ('～', 1),
        ('呀', 1),
        ('啦', 1),
        ('呢', 1),
        ('哦', 1),
        ('嘛', 1),
    ]
    
    best_pos = -1
    for marker, offset in end_markers:
        pos = text.rfind(marker)
        if pos > min_length and pos > best_pos:
            best_pos = pos
            break
    
    if best_pos > min_length:
        text = text[:best_pos+1]
    
    return text.strip()


def single_inference(args):
    """单次推理"""
    print("="*70)
    print("ERNIE 4.5 单次推理")
    print("="*70)
    
    # 加载模型
    model, tokenizer, config = load_model(args.model_path)
    
    # 生成
    print(f"\n用户: {args.prompt}")
    print(f"助手: ", end="", flush=True)
    
    response = generate_text(
        model, tokenizer, config, args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        use_chat_format=args.chat_format
    )
    
    print(response)
    print("\n" + "="*70)


def chat_mode(args):
    """对话模式"""
    print("="*70)
    print("ERNIE 4.5 对话模式")
    print("="*70)
    print("输入 'exit' 或 'quit' 退出")
    print("="*70)
    
    # 加载模型
    model, tokenizer, config = load_model(args.model_path)
    
    print("\n开始对话...")
    print()
    
    while True:
        try:
            user_input = input("用户: ").strip()
            
            if user_input.lower() in ['exit', 'quit', '退出']:
                print("再见！")
                break
            
            if not user_input:
                continue
            
            print("助手: ", end="", flush=True)
            
            response = generate_text(
                model, tokenizer, config, user_input,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                use_chat_format=args.chat_format
            )
            
            print(response)
            print()
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="ERNIE 4.5 CPU推理")
    parser.add_argument("--model-path", type=str, default="ernie_model", help="模型目录路径")
    parser.add_argument("--prompt", type=str, help="输入提示（单次推理模式）")
    parser.add_argument("--max-tokens", type=int, default=100, help="最大生成token数")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p采样参数")
    parser.add_argument("--chat", action="store_true", help="启动对话模式")
    parser.add_argument("--no-chat-format", dest="chat_format", action="store_false", help="不使用chat格式")
    parser.set_defaults(chat_format=True)
    
    args = parser.parse_args()
    
    try:
        if args.chat:
            chat_mode(args)
        elif args.prompt:
            single_inference(args)
        else:
            print("错误: 请指定 --prompt 进行单次推理，或使用 --chat 启动对话模式")
            return 1
        
        return 0
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

