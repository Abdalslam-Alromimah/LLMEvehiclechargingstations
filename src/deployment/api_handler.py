# src/deployment/api_handler.py
"""API request handling utilities"""
import logging
from typing import Dict, Any
import time

class APIHandler:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_request(self, request_data: Dict[str, Any]) -> bool:
        """Validate API request data"""
        required_fields = ['question']
        
        for field in required_fields:
            if field not in request_data:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        return True
    
    def format_response(self, response: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Format API response"""
        return {
            'response': response,
            'timestamp': time.time(),
            'metadata': metadata or {}
        }