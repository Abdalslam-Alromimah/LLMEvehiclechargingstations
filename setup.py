#!/usr/bin/env python3
"""Setup script for LLM fine-tuning pipeline"""

import os
import sys
import subprocess
import logging
from pathlib import Path

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/raw',
        'data/processed', 
        'data/pdfs',
        'models',
        'results',
        'logs',
        'deployment',
        'monitoring'
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logging.info(f"Created directory: {dir_path}")

def install_dependencies():
    """Install Python dependencies"""
    logging.info("Installing Python dependencies...")
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True)
        logging.info("Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        logging.error(f"Failed to install dependencies: {e}")
        sys.exit(1)

def download_nltk_data():
    """Download required NLTK data"""
    import nltk
    
    logging.info("Downloading NLTK data...")
    try:
        nltk.download('punkt')
        nltk.download('stopwords')
        logging.info("NLTK data downloaded successfully")
    except Exception as e:
        logging.error(f"Failed to download NLTK data: {e}")

def check_gpu():
    """Check GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            logging.info(f"GPU available: {gpu_count} device(s)")
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                logging.info(f"GPU {i}: {gpu_name}")
        else:
            logging.warning("No GPU available - training will be slow")
    except ImportError:
        logging.error("PyTorch not installed")

def create_env_template():
    """Create environment template file"""
    env_template = """# Environment variables for LLM Pipeline
# Copy this file to .env and fill in your values

# API Keys
#OPENAI_API_KEY=
#WANDB_API_KEY=
#JWT_SECRET_KEY=

# Paths
MODEL_CACHE_DIR=./models
DATA_DIR=./data

# Database
DATABASE_URL=postgresql://user:pass@localhost/dbname

# Monitoring
PROMETHEUS_PORT=9090
GRAFANA_PORT=3000
"""
    
    with open('.env.template', 'w') as f:
        f.write(env_template)
    
    logging.info("Created .env.template file")

def main():
    setup_logging()
    logging.info("Starting LLM Pipeline setup...")
    
    create_directories()
    install_dependencies()
    download_nltk_data()
    check_gpu()
    create_env_template()
    
    logging.info("Setup completed successfully!")
    logging.info("Next steps:")
    logging.info("1. Copy .env.template to .env and fill in your API keys")
    logging.info("2. Place your PDF documents in data/pdfs/")
    logging.info("3. Run: python main.py --config config/config.yaml")

if __name__ == "__main__":
    main()