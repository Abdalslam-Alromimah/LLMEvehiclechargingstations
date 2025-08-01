# src/orchestration/workflow.py
"""Complete pipeline orchestration - FINAL CORRECTED VERSION"""
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import json
import os
import yaml
from datetime import datetime

# (Imports remain the same)
from src.data_collection.web_scraper import DomainWebScraper
from src.data_collection.pdf_extractor import PDFExtractor
from src.data_processing.cleaner import DataCleaner
from src.data_processing.deduplicator import SemanticDeduplicator
from src.dataset_preparation.qa_generator import QAGenerator
from src.training.fine_tuner import LoRAFineTuner
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.benchmark_creator import EVChargingBenchmark
from src.deployment.model_server import create_app
from src.utils.config import PipelineConfig

@dataclass
class PipelineResults:
    stage: str
    status: str
    metrics: Dict[str, Any]
    artifacts: Dict[str, str]
    execution_time: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
class LLMPipelineOrchestrator:
    # (Other methods like __init__, validate_config, run_pipeline, etc., remain the same)
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.results: List[PipelineResults] = []
        
    def validate_config(self):
        """Validate pipeline configuration with enhanced checks"""
        self.logger.info("Validating pipeline configuration")
        
        required_fields = [
            'domain', 'data_sources', 'model', 
            'training', 'dataset_preparation', 'api_keys'
        ]
        
        for field in required_fields:
            if not hasattr(self.config, field):
                raise ValueError(f"Missing required configuration section: {field}")
            if not getattr(self.config, field):
                raise ValueError(f"Empty configuration section: {field}")
        
        if not self.config.model.base_model:
            raise ValueError("Base model must be specified in the model configuration")
            
        if not self.config.api_keys.get('openai'):
            raise ValueError("OpenAI API key must be specified in api_keys configuration")
            
        self.logger.info("Configuration validation passed")
    
    async def run_pipeline(self, stage: str = "full_pipeline"):
        """Execute the complete pipeline or specific stage with better error handling"""
        self.logger.info(f"Starting pipeline execution: {stage}")
        
        try:
            self.validate_config()
            
            if stage == "full_pipeline":
                await self._run_full_pipeline()
            elif stage == "data_collection":
                await self._run_data_collection()
            elif stage == "data_processing":
                await self._run_data_processing()
            elif stage == "training":
                await self._run_training()
            elif stage == "evaluation":
                await self._run_evaluation()
            elif stage == "deployment":
                await self._run_deployment()
            else:
                raise ValueError(f"Unknown pipeline stage: {stage}")
                
        except Exception as e:
            self.logger.error(f"Pipeline execution failed at stage {stage}: {str(e)}", exc_info=True)
            self.results.append(PipelineResults(
                stage=stage,
                status="failed",
                metrics={"error": str(e)},
                artifacts={},
                execution_time=0
            ))
            raise
        
        self.logger.info("Pipeline execution completed successfully")
    
    async def _run_full_pipeline(self):
        """Execute complete end-to-end pipeline with stage tracking"""
        stages = ["data_collection", "data_processing", "training", "evaluation", "deployment"]
        for stage in stages:
            self.logger.info(f"--- Executing Pipeline Stage: {stage.upper()} ---")
            try:
                await getattr(self, f"_run_{stage}")()
            except Exception as e:
                self.logger.error(f"Stage {stage} failed, aborting pipeline")
                raise
    
    async def _run_data_collection(self):
        """Enhanced data collection stage with better error handling"""
        import time
        start_time = time.time()
        collected_data = []
        metrics = {}
        artifacts = {}

        try:
            if self.config.data_sources.get('web_scraping', {}).get('enabled', False):
                scraper = DomainWebScraper(self.config.data_sources['web_scraping'])
                urls = self.config.data_sources['web_scraping'].get('urls', [])
                if urls:
                    scraped_content = await scraper.scrape_domain_content(urls)
                    for content in scraped_content:
                        collected_data.append({'content': content.content, 'metadata': content.metadata, 'source': content.url, 'type': 'web'})
                    metrics['web_documents'] = len(scraped_content)

            if self.config.data_sources.get('pdf_extraction', {}).get('enabled', False):
                pdf_config = self.config.data_sources['pdf_extraction']
                extractor = PDFExtractor(pdf_config)
                for source_dir in pdf_config.get('source_dirs', []):
                    pdf_content = extractor.extract_from_directory(source_dir)
                    for content in pdf_content:
                        collected_data.append({'content': content.text, 'metadata': content.metadata, 'source': str(content.source), 'type': 'pdf'})
                    metrics['pdf_documents'] = len(pdf_content)
            
            data_path = Path("./data/raw/collected_data.json")
            data_path.parent.mkdir(parents=True, exist_ok=True)
            with open(data_path, 'w', encoding='utf-8') as f:
                json.dump(collected_data, f, indent=2, ensure_ascii=False)
            
            artifacts = {"raw_data": str(data_path)}
            metrics["total_documents"] = len(collected_data)
            
        except Exception as e:
            self.logger.error(f"Data collection failed: {str(e)}")
            raise

        finally:
            execution_time = time.time() - start_time
            result = PipelineResults(stage="data_collection", status="completed", metrics=metrics, artifacts=artifacts, execution_time=execution_time)
            self.results.append(result)
            self.logger.info(f"Data collection completed: {len(collected_data)} documents")

    async def _run_data_processing(self):
        """Enhanced data processing stage with validation"""
        import time
        start_time = time.time()
        metrics = {}
        artifacts = {}
        final_docs_count = 0

        try:
            raw_data_path = Path("./data/raw/collected_data.json")
            if not raw_data_path.exists():
                raise FileNotFoundError("Raw data not found. Run data collection first.")
            
            with open(raw_data_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            cleaner = DataCleaner(self.config.data_processing)
            cleaned_docs = cleaner.clean_pipeline(raw_data)
            
            deduplicator = SemanticDeduplicator(threshold=0.85)
            doc_texts = [doc.content for doc in cleaned_docs]
            unique_texts, unique_indices = deduplicator.deduplicate(doc_texts)
            final_docs = [cleaned_docs[i] for i in unique_indices]
            final_docs_count = len(final_docs)
            
            processed_data = [{'content': doc.content, 'metadata': doc.metadata, 'quality_score': doc.quality_score, 'source': doc.source} for doc in final_docs]
            
            processed_path = Path("./data/processed/cleaned_data.json")
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            with open(processed_path, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, indent=2, ensure_ascii=False)
            
            metrics = {"input_documents": len(raw_data), "final_documents": final_docs_count}
            artifacts = {"processed_data": str(processed_path)}
            
        except Exception as e:
            self.logger.error(f"Data processing failed: {str(e)}")
            raise

        finally:
            execution_time = time.time() - start_time
            result = PipelineResults(stage="data_processing", status="completed", metrics=metrics, artifacts=artifacts, execution_time=execution_time)
            self.results.append(result)
            self.logger.info(f"Data processing completed: {final_docs_count} documents")

    async def _run_training(self):
        """Training stage now using local QA generator"""
        import time
        start_time = time.time()
        
        processed_path = Path("./data/processed/cleaned_data.json")
        if not processed_path.exists():
            raise FileNotFoundError("Processed data not found. Run data processing first.")
        
        with open(processed_path, 'r', encoding='utf-8') as f:
            processed_data = json.load(f)
        
        qa_pairs = []
        if self.config.dataset_preparation.get('qa_generation', {}).get('enabled', False):
            # FIX: The configuration for the local QA generator is now much simpler.
            # No API key is needed.
            qa_config = {'domain': self.config.domain}
            
            qa_generator = QAGenerator(qa_config)
            context_chunks = [doc['content'] for doc in processed_data]
            qa_pairs = await qa_generator.generate_training_dataset(context_chunks)
        else:
            self.logger.warning("QA generation is disabled.")

        if not qa_pairs:
            raise ValueError("No QA pairs were generated. Cannot proceed with training.")

        fine_tuner = LoRAFineTuner(self.config)
        fine_tuner.setup_model()
        datasets = fine_tuner.prepare_dataset(qa_pairs)
        model_path = fine_tuner.train(datasets)

    async def _run_evaluation(self):
        """Placeholder for the evaluation stage"""
        self.logger.info("Evaluation stage is a placeholder.")
        pass

    async def _run_deployment(self):
        """Placeholder for the deployment stage"""
        self.logger.info("Deployment stage is a placeholder.")
        pass
        
    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Get a detailed summary of the pipeline's execution."""
        total_time = sum(r.execution_time for r in self.results)
        return {
            'total_execution_time': total_time,
            'stages_completed': [r.stage for r in self.results],
            'overall_status': 'completed' if all(r.status == 'completed' for r in self.results) else 'partial_or_failed',
            'stage_results': {r.stage: r.metrics for r in self.results}
        }