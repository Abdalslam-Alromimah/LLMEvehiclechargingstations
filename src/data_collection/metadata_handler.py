# src/data_collection/metadata_handler.py
"""Metadata extraction and management"""
import logging
from typing import Dict, Any
from datetime import datetime

class MetadataHandler:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def extract_metadata(self, content: str, source: str) -> Dict[str, Any]:
        """Extract metadata from content"""
        metadata = {
            'source': source,
            'extracted_at': datetime.now().isoformat(),
            'content_length': len(content),
            'word_count': len(content.split()),
            'paragraph_count': len([p for p in content.split('\n\n') if p.strip()])
        }
        
        return metadata
    
    def merge_metadata(self, *metadata_dicts: Dict[str, Any]) -> Dict[str, Any]:
        """Merge multiple metadata dictionaries"""
        merged = {}
        for metadata in metadata_dicts:
            merged.update(metadata)
        return merged