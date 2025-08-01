
# src/training/fine_tuner.py  
"""Fine-tuning implementation with LoRA/QLoRA"""
import torch
import logging
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
import wandb
from typing import Dict, List, Optional
import json
import os

class LoRAFineTuner:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.logger = logging.getLogger(__name__)
        
        # Initialize wandb for experiment tracking
        if config.get('use_wandb', True):
            wandb.init(
                project=f"llm-finetuning-{config.domain['topic'].replace(' ', '-')}",
                config=config.__dict__ if hasattr(config, '__dict__') else config
            )
    
    def setup_model(self):
        """Load model with QLoRA configuration"""
        from transformers import BitsAndBytesConfig
        
        self.logger.info(f"Loading base model: {self.config.model.base_model}")
        
        # 4-bit quantization config for memory efficiency
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model.base_model,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )
        
        # Prepare model for LoRA
        self.model.gradient_checkpointing_enable()
        
        # LoRA configuration
        lora_config = LoraConfig(
            r=self.config.model.lora_rank,
            lora_alpha=self.config.model.lora_alpha,
            target_modules=self.config.model.target_modules,
            lora_dropout=self.config.model.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        self.logger.info("Model setup completed with LoRA configuration")
    
    def prepare_dataset(self, qa_pairs: List) -> Dict[str, Dataset]:
        """Prepare training and validation datasets"""
        self.logger.info(f"Preparing dataset from {len(qa_pairs)} QA pairs")
        
        # Convert QA pairs to training format
        formatted_data = []
        for qa in qa_pairs:
            # Create instruction-following format
            instruction = f"Answer the following question about {self.config.domain['topic']}:"
            prompt = f"{instruction}\n\nQuestion: {qa.question}\n\nAnswer: {qa.answer}"
            
            formatted_data.append({
                'text': prompt,
                'input_ids': None,  # Will be tokenized later
                'labels': None
            })
        
        # Split into train/validation
        split_idx = int(0.9 * len(formatted_data))
        train_data = formatted_data[:split_idx]
        val_data = formatted_data[split_idx:]
        
        # Tokenize datasets
        train_dataset = self._tokenize_dataset(train_data)
        val_dataset = self._tokenize_dataset(val_data)
        
        self.logger.info(f"Dataset prepared: {len(train_dataset)} train, {len(val_dataset)} validation")
        
        return {
            'train': train_dataset,
            'validation': val_dataset
        }
    
    def _tokenize_dataset(self, data: List[Dict]) -> Dataset:
        """Tokenize dataset for training"""
        def tokenize_function(examples):
            # Tokenize the text
            tokenized = self.tokenizer(
                examples['text'],
                truncation=True,
                padding=False,
                max_length=self.config.model.max_length,
                return_tensors=None
            )
            
            # For causal LM, labels are the same as input_ids
            tokenized['labels'] = tokenized['input_ids'].copy()
            
            return tokenized
        
        # Convert to HuggingFace Dataset
        dataset = Dataset.from_list(data)
        
        # Apply tokenization
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset"
        )
        
        return tokenized_dataset
    
    def train(self, datasets: Dict[str, Dataset]) -> str:
        """Execute fine-tuning with experiment tracking"""
        self.logger.info("Starting fine-tuning process")
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir="./results",
            num_train_epochs=self.config.training.num_epochs,
            per_device_train_batch_size=self.config.training.batch_size,
            per_device_eval_batch_size=self.config.training.batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            warmup_steps=self.config.training.warmup_steps,
            learning_rate=self.config.training.learning_rate,
            fp16=self.config.training.fp16,
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=self.config.training.eval_steps,
            save_steps=self.config.training.save_steps,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="wandb" if self.config.get('use_wandb', True) else None,
            dataloader_pin_memory=False,
            remove_unused_columns=False
        )
        
        # Data collator for language modeling
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
            pad_to_multiple_of=8
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets['validation'],
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
        )
        
        # Start training
        trainer.train()
        
        # Save the final model
        model_save_path = f"./models/fine-tuned-{self.config.domain['topic'].replace(' ', '-')}"
        trainer.save_model(model_save_path)
        self.tokenizer.save_pretrained(model_save_path)
        
        # Save training metrics
        self._save_training_metrics(trainer, model_save_path)
        
        self.logger.info(f"Training completed. Model saved to: {model_save_path}")
        return model_save_path
    
    def _save_training_metrics(self, trainer, model_path: str):
        """Save training metrics and configuration"""
        metrics = {
            'final_train_loss': trainer.state.log_history[-2]['train_loss'] if len(trainer.state.log_history) > 1 else None,
            'final_eval_loss': trainer.state.log_history[-1]['eval_loss'] if trainer.state.log_history else None,
            'total_steps': trainer.state.global_step,
            'config': {
                'base_model': self.config.model.base_model,
                'lora_rank': self.config.model.lora_rank,
                'learning_rate': self.config.training.learning_rate,
                'num_epochs': self.config.training.num_epochs
            }
        }
        
        metrics_path = os.path.join(model_path, 'training_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)