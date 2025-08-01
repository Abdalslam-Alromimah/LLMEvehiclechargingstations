# src/utils/config.py
"""Configuration management utilities - FINAL CORRECTED VERSION"""
import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

# The ModelConfig and TrainingConfig classes are correct and remain unchanged.
@dataclass
class ModelConfig:
    base_model: str
    max_length: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])

@dataclass
class TrainingConfig:
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    num_epochs: int = 3
    warmup_steps: int = 100
    eval_steps: int = 500
    save_steps: int = 1000
    fp16: bool = True
    use_wandb: bool = True
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    dataloader_num_workers: int = 0

@dataclass
class PipelineConfig:
    """Master dataclass to hold the entire validated and structured pipeline configuration."""
    domain: Dict[str, Any]
    data_sources: Dict[str, Any]
    data_processing: Dict[str, Any]
    dataset_preparation: Dict[str, Any]
    model: ModelConfig
    training: TrainingConfig
    deployment: Dict[str, Any]
    # FIX: Added the 'api_keys' attribute. This is the critical fix that allows
    # the ConfigManager to load the api_keys section from config.yaml.
    api_keys: Dict[str, Any]
    
    # Optional global settings
    use_wandb: bool = True
    project_name: Optional[str] = None
    experiment_name: Optional[str] = None
    
class ConfigManager:
    """Loads, validates, and provides access to the pipeline configuration."""
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self._config = None
        
    def get_config(self) -> PipelineConfig:
        if self._config is None:
            self._load_config()
        return self._config
    
    def _load_config(self):
        """Loads the YAML file, resolves environment variables, and populates the PipelineConfig."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
        with open(self.config_path, 'r') as f:
            raw_config = yaml.safe_load(f)
        
        raw_config = self._resolve_env_vars(raw_config)
        
        model_config = self._safe_extract_config(raw_config.get('model', {}), ModelConfig)
        training_config = self._safe_extract_config(raw_config.get('training', {}), TrainingConfig)
        
        self._config = PipelineConfig(
            domain=raw_config.get('domain', {}),
            data_sources=raw_config.get('data_sources', {}),
            data_processing=raw_config.get('data_processing', {}),
            dataset_preparation=raw_config.get('dataset_preparation', {}),
            model=model_config,
            training=training_config,
            deployment=raw_config.get('deployment', {}),
            # FIX: Pass the 'api_keys' section from the loaded YAML to the PipelineConfig object.
            api_keys=raw_config.get('api_keys', {}), 
            use_wandb=raw_config.get('use_wandb', True),
            project_name=raw_config.get('project_name'),
            experiment_name=raw_config.get('experiment_name')
        )
    
    def _safe_extract_config(self, config_dict: Dict, config_class):
        """Safely extracts a subsection of the config, ignoring unknown fields."""
        import inspect
        valid_fields = set(inspect.signature(config_class).parameters)
        filtered_config = {k: v for k, v in config_dict.items() if k in valid_fields}
        return config_class(**filtered_config)
    
    def _resolve_env_vars(self, config: Any) -> Any:
        """Recursively resolves environment variable placeholders (e.g., ${VAR_NAME}) in the config."""
        if isinstance(config, dict):
            return {k: self._resolve_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._resolve_env_vars(item) for item in config]
        elif isinstance(config, str) and config.startswith('${') and config.endswith('}'):
            env_var_key = config[2:-1]
            return os.getenv(env_var_key, config) # Return original placeholder if not found
        return config