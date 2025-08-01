# src/training/experiment_tracker.py
"""Experiment tracking utilities"""
import logging
import json
from pathlib import Path
from typing import Dict, Any
from datetime import datetime

class ExperimentTracker:
    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.logger = logging.getLogger(__name__)
        self.experiment_dir = Path(f"experiments/{experiment_name}")
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {}
        self.config = {}
        
    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration"""
        self.config = config
        config_path = self.experiment_dir / "config.json"
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        self.logger.info(f"Logged experiment config to {config_path}")
    
    def log_metric(self, name: str, value: Any, step: int = None):
        """Log a metric value"""
        if name not in self.metrics:
            self.metrics[name] = []
        
        metric_entry = {
            'value': value,
            'timestamp': datetime.now().isoformat(),
            'step': step
        }
        
        self.metrics[name].append(metric_entry)
        
    def save_metrics(self):
        """Save all metrics to file"""
        metrics_path = self.experiment_dir / "metrics.json"
        
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
        
        self.logger.info(f"Saved experiment metrics to {metrics_path}")