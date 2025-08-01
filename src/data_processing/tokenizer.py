
# src/data_processing/tokenizer.py
"""Tokenization utilities"""
import logging
from transformers import AutoTokenizer
from typing import List, Dict, Any

class TokenizerUtils:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.logger = logging.getLogger(__name__)
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def tokenize_texts(self, texts: List[str], max_length: int = 512) -> Dict[str, Any]:
        """Tokenize a list of texts"""
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.tokenizer.encode(text))