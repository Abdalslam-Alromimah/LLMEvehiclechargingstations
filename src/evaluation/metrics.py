# src/evaluation/metrics.py
"""Additional evaluation metrics"""
import logging
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

class AdditionalMetrics:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    
    def calculate_semantic_similarity(self, references: List[str], predictions: List[str]) -> float:
        """Calculate semantic similarity using TF-IDF and cosine similarity"""
        try:
            all_texts = references + predictions
            tfidf_matrix = self.vectorizer.fit_transform(all_texts)
            
            ref_vectors = tfidf_matrix[:len(references)]
            pred_vectors = tfidf_matrix[len(references):]
            
            similarities = []
            for i in range(len(references)):
                sim = cosine_similarity(ref_vectors[i], pred_vectors[i])[0][0]
                similarities.append(sim)
            
            return np.mean(similarities)
        
        except Exception as e:
            self.logger.error(f"Error calculating semantic similarity: {str(e)}")
            return 0.0
    
    def calculate_diversity(self, texts: List[str]) -> float:
        """Calculate lexical diversity of generated texts"""
        if not texts:
            return 0.0
        
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        
        if len(all_words) == 0:
            return 0.0
        
        unique_words = len(set(all_words))
        total_words = len(all_words)
        
        return unique_words / total_words