# src/deployment/monitoring.py
from prometheus_client import Counter, Histogram, generate_latest
import logging
import time

# Metrics
REQUEST_COUNT = Counter('llm_requests_total', 'Total requests', ['endpoint', 'status'])
REQUEST_DURATION = Histogram('llm_request_duration_seconds', 'Request duration')
MODEL_INFERENCE_TIME = Histogram('model_inference_seconds', 'Model inference time')

class MonitoringMiddleware:
    def __init__(self, app):
        self.app = app
        
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            start_time = time.time()
            
            # Process request
            await self.app(scope, receive, send)
            
            # Record metrics
            duration = time.time() - start_time
            REQUEST_DURATION.observe(duration)
            
        else:
            await self.app(scope, receive, send)