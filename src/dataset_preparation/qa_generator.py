# src/dataset_preparation/qa_generator.py
"""
Generate training datasets using a local, open-source LLM loaded with bitsandbytes.
This corrected version uses a more reliable method for local model inference,
removing the need for the complex auto-gptq dependency.
"""
import asyncio
import logging
from typing import List, Dict, Any
import json
from dataclasses import dataclass
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

logger = logging.getLogger(__name__)

@dataclass
class QAPair:
    question: str
    answer: str
    context: str
    metadata: Dict[str, Any]

class QAGenerator:
    """
    Generates QA pairs using a local Hugging Face model loaded in 4-bit with bitsandbytes.
    This approach is memory-efficient and avoids complex installation issues.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.domain_topic = config['domain']['topic']
        self.model_name = "mistralai/Mistral-7B-Instruct-v0.2"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing QAGenerator with local model '{self.model_name}' on device '{self.device}'")

        # FIX: Use the same 4-bit quantization config as the fine-tuner for consistency and efficiency.
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config, # Apply the 4-bit config
            device_map="auto",
            trust_remote_code=True,
        )
        self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

    async def generate_training_dataset(self, context_chunks: List[str]) -> List[QAPair]:
        """Generate QA dataset from context chunks using the local model."""
        if not context_chunks:
            logger.warning("Empty context chunks list provided.")
            return []

        logger.info(f"Starting QA generation for {len(context_chunks)} chunks using local model.")
        all_qa_pairs = []

        for i, chunk in enumerate(context_chunks):
            logger.info(f"Processing chunk {i + 1}/{len(context_chunks)}")
            try:
                # Run synchronous model inference in an executor to avoid blocking the event loop
                loop = asyncio.get_running_loop()
                qa_list = await loop.run_in_executor(None, self._generate_qa_for_chunk, chunk)
                all_qa_pairs.extend(qa_list)
            except Exception as e:
                logger.error(f"Failed to generate QA for chunk {i}: {e}")

        logger.info(f"Successfully generated {len(all_qa_pairs)} QA pairs.")
        return all_qa_pairs

    def _generate_qa_for_chunk(self, context: str) -> List[QAPair]:
        """Synchronous method to generate QA pairs for a single chunk."""
        if not context or len(context.strip()) < 50:
            return []

        prompt = self._create_qa_prompt(context)
        
        try:
            generated_outputs = self.pipe(
                prompt,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
            )
            
            if generated_outputs and generated_outputs[0]:
                # The pipeline returns the full text including the prompt, so we extract just the completion.
                full_text = generated_outputs[0]['generated_text']
                json_part = full_text.split("[/INST]")[-1].strip()
                return self._parse_qa_response(json_part, context)
            else:
                logger.warning("Local model generated an empty response.")
                return []
        except Exception as e:
            logger.error(f"Local model inference failed: {e}")
            return []

    def _create_qa_prompt(self, context: str) -> str:
        """Create the user prompt for the local instruction-tuned model."""
        return f"""<s>[INST] You are an expert data creator for AI training. Your task is to generate 3 to 5 high-quality question-answer pairs based ONLY on the provided context about {self.domain_topic}.

**Context:**
---
{context}
---

**Instructions:**
- Questions must be diverse (ask about facts, procedures, definitions, etc.).
- Answers must be directly and completely sourced from the context text.
- Your entire output must be a single, valid JSON object. This object must contain one key: "qa_pairs". The value of "qa_pairs" must be an array of JSON objects, where each object has the keys "question", "answer", "difficulty", and "category".
- Do not add any text or explanation before or after the JSON object.
[/INST]"""

    def _parse_qa_response(self, response: str, context: str) -> List[QAPair]:
        """Safely parse the JSON response from the local model."""
        try:
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            if json_start == -1 or json_end == 0:
                logger.warning(f"No JSON object found in model response: {response[:200]}")
                return []
            
            json_str = response[json_start:json_end]
            data = json.loads(json_str)
            
            qa_data = data.get("qa_pairs", [])
            if not isinstance(qa_data, list): return []

            results = []
            for item in qa_data:
                question = item.get('question', '').strip()
                answer = item.get('answer', '').strip()
                if question and answer:
                    results.append(QAPair(question=question, answer=answer, context=context, metadata={'source': 'generated_by_mistral-7b'}))
            return results
        except Exception as e:
            logger.error(f"Failed to parse JSON from local model: {e}. Response snippet: {response[:200]}")
            return []