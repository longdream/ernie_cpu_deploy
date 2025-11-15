#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的Transformer层实现
用于ERNIE 4.5推理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    """RMS Normalization"""
    
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, x):
        # x: [batch, seq_len, hidden_size]
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    """RoPE (Rotary Position Embedding)"""
    
    def __init__(self, dim, max_position_embeddings=131072, base=500000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        # 预计算频率
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)
    
    def forward(self, x, seq_len):
        # 生成位置索引
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        
        # 生成sin和cos
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        
        return cos, sin


def rotate_half(x):
    """旋转输入的一半维度"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """应用RoPE"""
    # q, k: [batch, num_heads, seq_len, head_dim]
    # cos, sin: [seq_len, head_dim]
    
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention (GQA)"""
    
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // num_kv_heads
        
        # 投影层（权重将从checkpoint加载）
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        self.rotary_emb = RotaryEmbedding(head_dim)
    
    def forward(self, hidden_states, attention_mask=None, past_key_value=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # 投影
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # 重塑为多头
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # 应用RoPE
        kv_seq_len = k.shape[2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[2]
        
        cos, sin = self.rotary_emb(v, seq_len=kv_seq_len)
        
        # 只对当前的q和k应用RoPE（不包括past）
        if past_key_value is not None:
            # 使用最后的位置
            cos = cos[-seq_len:, :]
            sin = sin[-seq_len:, :]
        
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # KV缓存
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        
        past_key_value = (k, v)
        
        # 扩展KV头以匹配Q头
        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        
        # 注意力计算
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, -1)
        
        # 输出投影
        attn_output = self.o_proj(attn_output)
        
        return attn_output, past_key_value


class SwiGLU_FFN(nn.Module):
    """SwiGLU Feed-Forward Network"""
    
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
    
    def forward(self, x):
        # SwiGLU: gate(x) * silu(up(x))
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = F.silu(gate) * up
        output = self.down_proj(hidden)
        return output


class TransformerLayer(nn.Module):
    """完整的Transformer层"""
    
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']
        
        # 注意力
        self.input_layernorm = RMSNorm(self.hidden_size, eps=config.get('rms_norm_eps', 1e-5))
        self.self_attn = GroupedQueryAttention(
            hidden_size=config['hidden_size'],
            num_heads=config['num_attention_heads'],
            num_kv_heads=config['num_key_value_heads'],
            head_dim=config.get('head_dim', 128)
        )
        
        # FFN
        self.post_attention_layernorm = RMSNorm(self.hidden_size, eps=config.get('rms_norm_eps', 1e-5))
        self.mlp = SwiGLU_FFN(
            hidden_size=config['hidden_size'],
            intermediate_size=config['intermediate_size']
        )
    
    def forward(self, hidden_states, attention_mask=None, past_key_value=None):
        # 注意力 + 残差
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, past_key_value = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value
        )
        hidden_states = residual + hidden_states
        
        # FFN + 残差
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, past_key_value


class ErnieModel(nn.Module):
    """完整的ERNIE模型"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Embedding
        self.embed_tokens = nn.Embedding(config['vocab_size'], config['hidden_size'])
        
        # Transformer层
        self.layers = nn.ModuleList([
            TransformerLayer(config) for _ in range(config['num_hidden_layers'])
        ])
        
        # 最终LayerNorm
        self.norm = RMSNorm(config['hidden_size'], eps=config.get('rms_norm_eps', 1e-5))
    
    def forward(self, input_ids, attention_mask=None, past_key_values=None):
        # Embedding
        hidden_states = self.embed_tokens(input_ids)
        
        # 准备注意力mask
        if attention_mask is not None:
            # 转换为注意力分数的mask
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
        
        # 通过所有层
        new_past_key_values = []
        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            hidden_states, past_key_value = layer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_value=past_key_value
            )
            new_past_key_values.append(past_key_value)
        
        # 最终norm
        hidden_states = self.norm(hidden_states)
        
        return hidden_states, new_past_key_values


class ErnieForCausalLM(nn.Module):
    """ERNIE因果语言模型"""
    
    def __init__(self, config):
        super().__init__()
        self.model = ErnieModel(config)
        self.lm_head = nn.Linear(config['hidden_size'], config['vocab_size'], bias=False)
        
        # 可选：共享embedding和lm_head权重
        if config.get('tie_word_embeddings', True):
            self.lm_head.weight = self.model.embed_tokens.weight
    
    def forward(self, input_ids, attention_mask=None, past_key_values=None):
        hidden_states, past_key_values = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values
        )
        
        logits = self.lm_head(hidden_states)
        
        return logits, past_key_values
    
    def generate(
        self,
        input_ids,
        max_new_tokens=50,
        temperature=1.0,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        eos_token_id=2,
        pad_token_id=0,
        repetition_penalty=1.0
    ):
        """生成文本"""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        past_key_values = None
        generated = input_ids
        
        for _ in range(max_new_tokens):
            # 前向传播
            with torch.no_grad():
                logits, past_key_values = self.forward(
                    input_ids=generated[:, -1:] if past_key_values is not None else generated,
                    past_key_values=past_key_values
                )
            
            # 取最后一个token的logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(generated[i].tolist()):
                        # 如果logits为正，除以penalty；如果为负，乘以penalty
                        if next_token_logits[i, token_id] < 0:
                            next_token_logits[i, token_id] *= repetition_penalty
                        else:
                            next_token_logits[i, token_id] /= repetition_penalty
            
            # Top-k过滤
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            # Top-p过滤
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            # 采样或贪婪选择
            if do_sample:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # 添加到生成序列
            generated = torch.cat([generated, next_token], dim=1)
            
            # 检查是否生成了EOS
            if next_token.item() == eos_token_id:
                break
        
        return generated

