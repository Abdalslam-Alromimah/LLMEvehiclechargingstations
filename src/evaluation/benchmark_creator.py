
# src/evaluation/benchmark_creator.py
"""Domain-specific benchmark dataset creation"""
import logging
import json
from typing import List, Dict, Any
from dataclasses import dataclass
import random

@dataclass
class BenchmarkQuestion:
    question: str
    answer: str
    category: str
    difficulty: str
    metadata: Dict[str, Any]

class EVChargingBenchmark:
    """Electric Vehicle Charging domain benchmark creator"""
    
    def __init__(self):
        self.categories = {
            "technical_specifications": [
                "What are the different types of EV charging connectors?",
                "What is the difference between AC and DC charging?",
                "What charging speeds are available for different connector types?",
                "What is the typical voltage range for Level 2 charging?",
                "How does CCS charging differ from CHAdeMO?"
            ],
            "installation_requirements": [
                "What electrical requirements are needed for a Level 2 home charger?",
                "Do I need a permit to install an EV charging station?",
                "What is the recommended installation location for home charging?",
                "What safety features should an EV charging station have?",
                "How much space is required around a charging station?"
            ],
            "pricing_information": [
                "What factors affect public EV charging costs?",
                "How is EV charging typically priced - per kWh or per minute?",
                "What are typical installation costs for home EV chargers?",
                "Are there government incentives for EV charging station installation?",
                "How do subscription models work for public charging networks?"
            ],
            "compatibility": [
                "Which EVs are compatible with Tesla Superchargers?",
                "Can all EVs use CCS charging stations?",
                "What adapter do I need to charge a Tesla at non-Tesla stations?",
                "Are Level 1 chargers compatible with all electric vehicles?",
                "How do I know if my EV supports bidirectional charging?"
            ],
            "troubleshooting": [
                "Why isn't my EV charging station working?",
                "What should I do if charging stops unexpectedly?",
                "How do I reset an EV charging station?",
                "Why is my EV charging slower than expected?",
                "What do the error codes on charging stations mean?"
            ]
        }
        
        self.difficulty_levels = ["beginner", "intermediate", "advanced"]
        self.logger = logging.getLogger(__name__)
    
    def create_benchmark_dataset(self, size: int = 500) -> List[BenchmarkQuestion]:
        """Generate domain-specific evaluation dataset"""
        self.logger.info(f"Creating benchmark dataset with {size} questions")
        
        benchmark_data = []
        questions_per_category = size // len(self.categories)
        
        for category, base_questions in self.categories.items():
            category_questions = self._generate_category_questions(
                category, base_questions, questions_per_category
            )
            benchmark_data.extend(category_questions)
        
        # Shuffle to randomize order
        random.shuffle(benchmark_data)
        
        self.logger.info(f"Generated {len(benchmark_data)} benchmark questions")
        return benchmark_data[:size]  # Ensure exact size
    
    def _generate_category_questions(self, category: str, base_questions: List[str], 
                                   count: int) -> List[BenchmarkQuestion]:
        """Generate questions for specific category"""
        questions = []
        
        # Use base questions and generate variations
        for i in range(count):
            base_q = base_questions[i % len(base_questions)]
            
            # Generate answer based on category and question
            answer = self._generate_answer(category, base_q)
            
            # Assign difficulty
            difficulty = self.difficulty_levels[i % len(self.difficulty_levels)]
            
            question = BenchmarkQuestion(
                question=base_q,
                answer=answer,
                category=category,
                difficulty=difficulty,
                metadata={
                    'domain': 'electric_vehicle_charging',
                    'generated': True,
                    'source': 'benchmark_creator'
                }
            )
            
            questions.append(question)
        
        return questions
    
    def _generate_answer(self, category: str, question: str) -> str:
        """Generate realistic answers for benchmark questions"""
        # This would typically use domain knowledge or LLM generation
        # For demo purposes, providing template answers
        
        answer_templates = {
            "technical_specifications": "The technical specifications include industry-standard protocols and voltage requirements that ensure safe and efficient charging across different vehicle types.",
            "installation_requirements": "Installation requires proper electrical infrastructure, safety certifications, and compliance with local building codes and utility requirements.",
            "pricing_information": "Pricing varies based on location, charging speed, network operator, and local electricity rates, typically ranging from $0.10 to $0.50 per kWh.",
            "compatibility": "Compatibility depends on the vehicle's charging port type and the station's connector, with adapters available for cross-compatibility in many cases.",
            "troubleshooting": "Troubleshooting involves checking connections, verifying power supply, and consulting the station's diagnostic system or user manual for specific error codes."
        }
        
        base_answer = answer_templates.get(category, "This requires domain-specific knowledge and proper technical understanding.")
        
        # Add question-specific context
        return f"{base_answer} {self._add_specific_context(question)}"
    
    def _add_specific_context(self, question: str) -> str:
        """Add question-specific context to answers"""
        if "connector" in question.lower():
            return "Common connector types include J1772, CCS1/CCS2, CHAdeMO, and Tesla proprietary connectors."
        elif "level 2" in question.lower():
            return "Level 2 charging typically operates at 240V and provides 3-19.2 kW of power."
        elif "cost" in question.lower() or "price" in question.lower():
            return "Costs can vary significantly based on location, time of day, and charging network membership."
        elif "install" in question.lower():
            return "Professional installation is recommended to ensure safety and code compliance."
        else:
            return "Consult manufacturer specifications and local regulations for detailed requirements."