# src/dataset_preparation/augmentor.py
"""Data augmentation utilities"""
import logging
from typing import List, Dict, Any
import random

class DataAugmentor:
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def augment_qa_pairs(self, qa_pairs: List[Dict]) -> List[Dict]:
        """Augment QA pairs with variations"""
        augmented = []
        
        for qa in qa_pairs:
            # Original pair
            augmented.append(qa)
            
            # Add simple variations
            if random.random() < 0.3:  # 30% chance
                varied_question = self._vary_question(qa['question'])
                if varied_question != qa['question']:
                    augmented.append({
                        **qa,
                        'question': varied_question,
                        'metadata': {**qa.get('metadata', {}), 'augmented': True}
                    })
        
        self.logger.info(f"Augmented {len(qa_pairs)} to {len(augmented)} QA pairs")
        return augmented
    
    def _vary_question(self, question: str) -> str:
        """Create simple question variations"""
        variations = [
            lambda q: q.replace("What is", "Can you explain"),
            lambda q: q.replace("How do", "What's the way to"),
            lambda q: q.replace("?", " exactly?") if not q.endswith(" exactly?") else q
        ]
        
        variation = random.choice(variations)
        return variation(question)