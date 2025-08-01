# src/training/lora_config.py
"""LoRA configuration utilities"""
import logging
from typing import List, Dict, Any

class LoRAConfigBuilder:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def get_target_modules(self, model_type: str) -> List[str]:
        """Get appropriate target modules for different model types"""
        
        target_modules_map = {
            'llama': ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            'mistral': ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            'qwen': ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            'phi': ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            'default': ["q_proj", "v_proj", "k_proj", "o_proj"]
        }
        
        # Detect model type from string
        model_type_lower = model_type.lower()
        for key in target_modules_map:
            if key in model_type_lower:
                return target_modules_map[key]
        
        return target_modules_map['default']
    
    def optimize_lora_config(self, model_size: str, available_memory_gb: int) -> Dict[str, Any]:
        """Optimize LoRA configuration based on model size and available memory"""
        
        configs = {
            'small': {'rank': 8, 'alpha': 16, 'dropout': 0.05},
            'medium': {'rank': 16, 'alpha': 32, 'dropout': 0.1},
            'large': {'rank': 32, 'alpha': 64, 'dropout': 0.1},
            'xl': {'rank': 64, 'alpha': 128, 'dropout': 0.1}
        }
        
        # Adjust based on available memory
        if available_memory_gb < 8:
            return configs['small']
        elif available_memory_gb < 16:
            return configs['medium']
        elif available_memory_gb < 32:
            return configs['large']
        else:
            return configs['xl']