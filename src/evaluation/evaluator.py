# src/evaluation/evaluator.py
"""Comprehensive model evaluation"""
import torch
import logging
import time
import numpy as np
from typing import Dict, List, Any, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import json
from dataclasses import dataclass

@dataclass
class EvaluationResults:
    rouge_scores: Dict[str, float]
    bleu_score: float
    exact_match: float
    semantic_similarity: float
    latency_metrics: Dict[str, float]
    throughput: float
    
class ModelEvaluator:
    def __init__(self, config: Dict):
        self.config = config
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.logger = logging.getLogger(__name__)
        
    def evaluate_model(self, model_path: str, test_dataset: List[Dict]) -> EvaluationResults:
        """Comprehensive model evaluation"""
        self.logger.info(f"Starting evaluation with {len(test_dataset)} test samples")
        
        # Load fine-tuned model
        model, tokenizer = self._load_model(model_path)
        
        # Create text generation pipeline
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Collect evaluation metrics
        rouge_scores = []
        bleu_scores = []
        exact_matches = []
        latencies = []
        
        for i, sample in enumerate(test_dataset):
            start_time = time.time()
            
            # Generate prediction
            prediction = self._generate_prediction(generator, sample['question'])
            
            inference_time = time.time() - start_time
            latencies.append(inference_time)
            
            # Calculate metrics
            rouge_score = self._calculate_rouge(sample['answer'], prediction)
            bleu_score = self._calculate_bleu(sample['answer'], prediction)
            exact_match = self._calculate_exact_match(sample['answer'], prediction)
            
            rouge_scores.append(rouge_score)
            bleu_scores.append(bleu_score)
            exact_matches.append(exact_match)
            
            if (i + 1) % 10 == 0:
                self.logger.info(f"Evaluated {i + 1}/{len(test_dataset)} samples")
        
        # Aggregate results
        results = self._aggregate_results(rouge_scores, bleu_scores, exact_matches, latencies)
        
        self.logger.info("Evaluation completed")
        return results
    
    def _load_model(self, model_path: str):
        """Load fine-tuned model for evaluation"""
        self.logger.info(f"Loading model from: {model_path}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load base model and apply LoRA weights
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model.base_model,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Load LoRA weights
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()  # Merge LoRA weights
        
        return model, tokenizer
    
    def _generate_prediction(self, generator, question: str) -> str:
        """Generate prediction using the fine-tuned model"""
        instruction = f"Answer the following question about {self.config.domain['topic']}:"
        prompt = f"{instruction}\n\nQuestion: {question}\n\nAnswer:"
        
        try:
            outputs = generator(
                prompt,
                max_new_tokens=256,
                temperature=0.7,
                do_sample=True,
                pad_token_id=generator.tokenizer.eos_token_id,
                return_full_text=False
            )
            
            prediction = outputs[0]['generated_text'].strip()
            
            # Clean up the prediction
            if prediction.startswith("Answer:"):
                prediction = prediction[7:].strip()
            
            return prediction
            
        except Exception as e:
            self.logger.error(f"Error generating prediction: {str(e)}")
            return ""
    
    def _calculate_rouge(self, reference: str, prediction: str) -> Dict[str, float]:
        """Calculate ROUGE scores"""
        scores = self.rouge_scorer.score(reference, prediction)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def _calculate_bleu(self, reference: str, prediction: str) -> float:
        """Calculate BLEU score"""
        reference_tokens = reference.lower().split()
        prediction_tokens = prediction.lower().split()
        
        smoothing = SmoothingFunction().method1
        
        try:
            bleu_score = sentence_bleu(
                [reference_tokens], 
                prediction_tokens,
                smoothing_function=smoothing
            )
            return bleu_score
        except:
            return 0.0
    
    def _calculate_exact_match(self, reference: str, prediction: str) -> float:
        """Calculate exact match score"""
        return 1.0 if reference.strip().lower() == prediction.strip().lower() else 0.0
    
    def _aggregate_results(self, rouge_scores: List[Dict], bleu_scores: List[float], 
                          exact_matches: List[float], latencies: List[float]) -> EvaluationResults:
        """Aggregate evaluation metrics"""
        
        # Average ROUGE scores
        avg_rouge = {
            'rouge1': np.mean([score['rouge1'] for score in rouge_scores]),
            'rouge2': np.mean([score['rouge2'] for score in rouge_scores]),
            'rougeL': np.mean([score['rougeL'] for score in rouge_scores])
        }
        
        # Other metrics
        avg_bleu = np.mean(bleu_scores)
        avg_exact_match = np.mean(exact_matches)
        
        # Latency metrics
        latency_metrics = {
            'mean_latency': np.mean(latencies),
            'median_latency': np.median(latencies),
            'p95_latency': np.percentile(latencies, 95),
            'p99_latency': np.percentile(latencies, 99)
        }
        
        # Throughput (requests per second)
        throughput = 1.0 / latency_metrics['mean_latency'] if latency_metrics['mean_latency'] > 0 else 0
        
        return EvaluationResults(
            rouge_scores=avg_rouge,
            bleu_score=avg_bleu,
            exact_match=avg_exact_match,
            semantic_similarity=avg_rouge['rougeL'],  # Use ROUGE-L as semantic similarity proxy
            latency_metrics=latency_metrics,
            throughput=throughput
        )
    
    def compare_with_baseline(self, fine_tuned_results: EvaluationResults, 
                             baseline_results: EvaluationResults) -> Dict[str, float]:
        """Compare fine-tuned model with baseline"""
        improvements = {
            'rouge1_improvement': fine_tuned_results.rouge_scores['rouge1'] - baseline_results.rouge_scores['rouge1'],
            'rouge2_improvement': fine_tuned_results.rouge_scores['rouge2'] - baseline_results.rouge_scores['rouge2'],
            'rougeL_improvement': fine_tuned_results.rouge_scores['rougeL'] - baseline_results.rouge_scores['rougeL'],
            'bleu_improvement': fine_tuned_results.bleu_score - baseline_results.bleu_score,
            'exact_match_improvement': fine_tuned_results.exact_match - baseline_results.exact_match,
            'latency_change': fine_tuned_results.latency_metrics['mean_latency'] - baseline_results.latency_metrics['mean_latency']
        }
        
        return improvements