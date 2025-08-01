# main.py - Entry point for the LLM fine-tuning pipeline
"""
End-to-end LLM Fine-tuning Pipeline
Supports data collection, processing, training, evaluation, and deployment
"""

import argparse
import logging
import yaml  
import os
import sys
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

project_root = Path(__file__).parent
dotenv_path = project_root / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
    print("Successfully loaded environment variables from .env file.")
else:
    # This provides a clear warning if the .env file is missing entirely.
    print(f"Warning: .env file not found at {dotenv_path}. The application will rely on system-level environment variables.")

if not os.getenv("OPENAI_API_KEY"):
    raise EnvironmentError("CRITICAL: OPENAI_API_KEY is not set. Please ensure it is present in your .env file or system environment.")


# Ensure src directory structure exists
def setup_project_structure():
    """Create necessary directories and __init__.py files"""
    directories = [
        "src", "src/utils", "src/orchestration", "src/data_collection",
        "src/data_processing", "src/dataset_preparation", "src/training",
        "src/evaluation", "src/deployment", "config", "data/raw",
        "data/processed", "models", "results", "logs"
    ]
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        if dir_path.startswith("src/"):
            (Path(dir_path) / "__init__.py").touch(exist_ok=True)

setup_project_structure()

# Add src to Python path
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

try:
    from src.orchestration.workflow import LLMPipelineOrchestrator
    from src.utils.logger import setup_logging
    from src.utils.config import ConfigManager
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure all source files are in place and dependencies are installed.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="LLM Fine-tuning Pipeline")
    parser.add_argument("--config", required=True, help="Path to the main configuration file (e.g., config/config.yaml)")
    parser.add_argument("--stage", choices=["data_collection", "data_processing", "training", "evaluation", "deployment", "full_pipeline"], default="full_pipeline", help="The pipeline stage to execute.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the configuration without executing the pipeline.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    args = parser.parse_args()
    
    logger = setup_logging(log_level=args.log_level)
    
    try:
        if not Path(args.config).exists():
            raise FileNotFoundError(f"Configuration file not found at: {args.config}")
        
        logger.info(f"Loading configuration from: {args.config}")
        config_manager = ConfigManager(args.config)
        config = config_manager.get_config()
        
        orchestrator = LLMPipelineOrchestrator(config)
        
        if args.dry_run:
            logger.info("Performing dry run...")
            orchestrator.validate_config()
            logger.info("✓ Configuration validation passed successfully!")
            return
        
        logger.info(f"Starting pipeline execution for stage: '{args.stage}'")
        start_time = datetime.now()
        
        import asyncio
        asyncio.run(orchestrator.run_pipeline(stage=args.stage))
        
        total_time = datetime.now() - start_time
        logger.info(f"Pipeline execution completed successfully in {total_time}")
        
        summary = orchestrator.get_pipeline_summary()
        logger.info("=== Pipeline Execution Summary ===")
        for key, value in summary.items():
            logger.info(f"- {key}: {value}")
        
    except KeyboardInterrupt:
        logger.warning("Pipeline execution was manually interrupted by the user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline execution failed with an unhandled exception: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()