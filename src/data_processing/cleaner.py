# src/data_processing/cleaner.py
"""Data cleaning and quality filtering"""
import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass
import langdetect
from collections import Counter

@dataclass
class CleanedDocument:
    content: str
    metadata: Dict[str, Any]
    quality_score: float
    source: str

class DataCleaner:
    def __init__(self, config: Dict):
        self.config = config
        self.min_length = config.get('min_text_length', 100)
        self.max_length = config.get('max_text_length', 10000)
        self.target_language = config.get('language', 'en')
        self.logger = logging.getLogger(__name__)
        
    def clean_pipeline(self, raw_documents: List[Dict]) -> List[CleanedDocument]:
        """Multi-stage cleaning pipeline"""
        self.logger.info(f"Starting cleaning pipeline for {len(raw_documents)} documents")
        
        cleaned_docs = []
        stats = {
            'total': len(raw_documents),
            'filtered_length': 0,
            'filtered_language': 0,
            'filtered_quality': 0,
            'cleaned': 0
        }
        
        for doc in raw_documents:
            try:
                # Basic filtering
                if not self._length_filter(doc.get('content', '')):
                    stats['filtered_length'] += 1
                    continue
                
                # Language detection
                if not self._language_filter(doc.get('content', '')):
                    stats['filtered_language'] += 1
                    continue
                
                # Quality assessment
                quality_score = self._assess_quality(doc.get('content', ''))
                if quality_score < 0.5:  # Minimum quality threshold
                    stats['filtered_quality'] += 1
                    continue
                
                # Clean the content
                cleaned_content = self._clean_content(doc.get('content', ''))
                
                if cleaned_content:
                    cleaned_doc = CleanedDocument(
                        content=cleaned_content,
                        metadata=doc.get('metadata', {}),
                        quality_score=quality_score,
                        source=doc.get('source', 'unknown')
                    )
                    cleaned_docs.append(cleaned_doc)
                    stats['cleaned'] += 1
                    
            except Exception as e:
                self.logger.warning(f"Error cleaning document: {str(e)}")
        
        self.logger.info(f"Cleaning completed. Stats: {stats}")
        return cleaned_docs
    
    def _length_filter(self, content: str) -> bool:
        """Filter documents by length"""
        length = len(content.strip())
        return self.min_length <= length <= self.max_length
    
    def _language_filter(self, content: str) -> bool:
        """Filter documents by language"""
        try:
            detected_lang = langdetect.detect(content)
            return detected_lang == self.target_language
        except:
            # If language detection fails, assume it's valid
            return True
    
    def _assess_quality(self, content: str) -> float:
        """Assess content quality using various heuristics"""
        if not content.strip():
            return 0.0
        
        score = 1.0
        
        # Check for minimum sentence structure
        sentences = re.split(r'[.!?]+', content)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        
        if avg_sentence_length < 3:  # Very short sentences
            score *= 0.7
        elif avg_sentence_length > 50:  # Very long sentences
            score *= 0.8
        
        # Check for excessive repetition
        words = content.lower().split()
        if len(words) > 10:
            word_counts = Counter(words)
            most_common = word_counts.most_common(1)[0][1]
            repetition_ratio = most_common / len(words)
            
            if repetition_ratio > 0.1:  # More than 10% repetition
                score *= (1 - repetition_ratio)
        
        # Check for coherence (basic heuristic)
        uppercase_ratio = sum(1 for c in content if c.isupper()) / max(len(content), 1)
        if uppercase_ratio > 0.3:  # Too much uppercase
            score *= 0.6
        
        # Check for special characters ratio
        special_chars = sum(1 for c in content if not c.isalnum() and not c.isspace())
        special_ratio = special_chars / max(len(content), 1)
        if special_ratio > 0.2:  # Too many special characters
            score *= 0.7
        
        return max(0.0, min(1.0, score))
    
    def _clean_content(self, content: str) -> str:
        """Clean and normalize content"""
        if not content:
            return ""
        
        # Remove excessive whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Remove or replace special characters
        content = re.sub(r'[^\w\s\.,!?;:()\-\'""]', ' ', content)
        
        # Fix common encoding issues
        content = content.replace('\u00a0', ' ')  # Non-breaking space
        content = content.replace('\u2013', '-')  # En dash
        content = content.replace('\u2014', '-')  # Em dash
        content = content.replace('\u201c', '"')  # Left double quote
        content = content.replace('\u201d', '"')  # Right double quote
        
        # Remove very short lines (likely navigation or headers)
        lines = content.split('\n')
        meaningful_lines = []
        for line in lines:
            line = line.strip()
            if len(line) > 20 and not self._is_navigation_line(line):
                meaningful_lines.append(line)
        
        content = '\n'.join(meaningful_lines)
        
        # Final cleanup
        content = re.sub(r'\n\s*\n', '\n\n', content)  # Normalize paragraph breaks
        content = content.strip()
        
        return content
    
    def _is_navigation_line(self, line: str) -> bool:
        """Detect navigation or menu items"""
        nav_indicators = [
            'home', 'about', 'contact', 'menu', 'navigation', 
            'login', 'register', 'search', 'copyright', '©',
            'privacy policy', 'terms of service', 'cookie'
        ]
        
        line_lower = line.lower()
        
        # Check for navigation indicators
        if any(indicator in line_lower for indicator in nav_indicators):
            return True
        
        # Check for short lines with common navigation patterns
        if len(line.split()) <= 3 and ('|' in line or '>' in line or '•' in line):
            return True
        
        return False