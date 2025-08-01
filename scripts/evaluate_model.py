#!/usr/bin/env python3
"""Script to evaluate a trained model"""

import sys
import json
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.benchmark_creator import EVChargingBenchmark
from src.utils.config import ConfigManager

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--model-path", required=True, help="Path to trained model")
    parser.add_argument("--config", required=True, help="Configuration file")
    parser.add_argument("--benchmark-size", type=int, default=100, help="Benchmark dataset size")
    parser.add_argument("--output", default="evaluation_results.json", help="Output file")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        config_manager = ConfigManager(args.config)
        config = config_manager.get_config()
        
        # Create benchmark dataset
        benchmark_creator = EVChargingBenchmark()
        benchmark_questions = benchmark_creator.create_benchmark_dataset(args.benchmark_size)
        
        # Convert to evaluation format
        test_dataset = []
        for q in benchmark_questions:
            test_dataset.append({
                'question': q.question,
                'answer': q.answer,
                'category': q.category,
                'difficulty': q.difficulty
            })
        
        # Evaluate model
        evaluator = ModelEvaluator(config.__dict__)
        results = evaluator.evaluate_model(args.model_path, test_dataset)
        
        # Save results
        output_data = {
            'model_path': args.model_path,
            'benchmark_size': len(test_dataset),
            'rouge_scores': results.rouge_scores,
            'bleu_score': results.bleu_score,
            'exact_match': results.exact_match,
            'latency_metrics': results.latency_metrics,
            'throughput': results.throughput
        }
        
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Evaluation completed. Results saved to {args.output}")
        logger.info(f"ROUGE-L: {results.rouge_scores['rougeL']:.3f}")
        logger.info(f"BLEU: {results.bleu_score:.3f}")
        logger.info(f"Exact Match: {results.exact_match:.3f}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()