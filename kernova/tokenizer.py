"""分词：封装 HuggingFace transformers。"""

from transformers import AutoTokenizer


class Tokenizer:
    def __init__(self, model_dir: str):
        self._tok = AutoTokenizer.from_pretrained(model_dir)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self._tok.decode(token_ids)
