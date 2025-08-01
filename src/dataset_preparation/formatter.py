# src/dataset_preparation/formatter.py
"""Dataset formatting utilities"""
import logging
from typing import List, Dict, Any

class DatasetFormatter:
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def format_for_training(self, qa_pairs: List[Dict]) -> List[Dict]:
        """Format QA pairs for training"""
        formatted = []
        
        for qa in qa_pairs:
            # Instruction-following format
            instruction = f"Answer the following question about {self.config.get('domain', {}).get('topic', 'the given topic')}:"
            
            formatted_text = f"{instruction}\n\nQuestion: {qa['question']}\n\nAnswer: {qa['answer']}"
            
            formatted.append({
                'text': formatted_text,
                'metadata': qa.get('metadata', {})
            })
        
        self.logger.info(f"Formatted {len(qa_pairs)} QA pairs for training")
        return formatted