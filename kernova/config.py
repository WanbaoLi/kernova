"""Qwen3 模型配置。"""

from dataclasses import dataclass


@dataclass
class Qwen3Config:
    hidden_size: int = 1024
    num_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8  # GQA
    head_dim: int = 64
    intermediate_size: int = 3072
    vocab_size: int = 151936
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 32768
