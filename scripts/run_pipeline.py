#!/usr/bin/env python3
"""Script to run the complete LLM pipeline"""

import asyncio
import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from main import main as run_main

def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/pipeline.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )

async def main():
    parser = argparse.ArgumentParser(description="Run LLM Fine-tuning Pipeline")
    parser.add_argument("--config", default="config/config.yaml", help="Configuration file path")
    parser.add_argument("--stage", choices=[
        "data_collection", "data_processing", "training", 
        "evaluation", "deployment", "full_pipeline"
    ], default="full_pipeline", help="Pipeline stage to run")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration only")
    
    args = parser.parse_args()
    
    setup_logging(args.log_level)
    
    # Prepare arguments for main function
    sys.argv = [
        "main.py",
        "--config", args.config,
        "--stage", args.stage
    ]
    
    if args.dry_run:
        sys.argv.append("--dry-run")
    
    # Run the main pipeline
    try:
        run_main()
    except Exception as e:
        logging.error(f"Pipeline execution failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())