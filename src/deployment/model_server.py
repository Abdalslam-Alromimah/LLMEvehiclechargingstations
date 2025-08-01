# src/deployment/model_server.py
"""Production model serving with FastAPI"""
import logging
import time
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, Security, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import jwt
import os

# Monitoring imports
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response

# Request/Response models
class GenerationRequest(BaseModel):
    question: str = Field(..., description="Question to answer")
    max_length: int = Field(default=512, ge=50, le=2048, description="Maximum response length")
    temperature: float = Field(default=0.7, ge=0.1, le=2.0, description="Generation temperature")
    domain_context: Optional[str] = Field(default=None, description="Additional domain context")

class GenerationResponse(BaseModel):
    response: str
    confidence: float
    latency_ms: float
    model_version: str
    status: str = "success"

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    memory_usage: Dict[str, Any]

# Metrics
REQUEST_COUNT = Counter('llm_requests_total', 'Total requests', ['endpoint', 'status'])
REQUEST_DURATION = Histogram('llm_request_duration_seconds', 'Request duration')
MODEL_INFERENCE_TIME = Histogram('model_inference_seconds', 'Model inference time')
ACTIVE_REQUESTS = Counter('llm_active_requests', 'Currently active requests')

class ModelServer:
    def __init__(self, model_path: str, config: Dict):
        self.model_path = model_path
        self.config = config
        self.model = None
        self.tokenizer = None
        self.generator = None
        self.logger = logging.getLogger(__name__)
        self.model_version = config.get('model_version', '1.0.0')
        
    async def load_model(self):
        """Load the fine-tuned model for serving"""
        try:
            self.logger.info(f"Loading model from: {self.model_path}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load base model
            base_model = AutoModelForCausalLM.from_pretrained(
                self.config['model']['base_model'],
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            # Load LoRA weights
            self.model = PeftModel.from_pretrained(base_model, self.model_path)
            self.model = self.model.merge_and_unload()
            
            # Create generation pipeline
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            self.logger.info("Model loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    async def generate_response(self, request: GenerationRequest) -> GenerationResponse:
        """Generate response using the fine-tuned model"""
        start_time = time.time()
        
        try:
            ACTIVE_REQUESTS.inc()
            
            # Prepare prompt
            instruction = f"Answer the following question about {self.config['domain']['topic']}:"
            context_part = f"\nContext: {request.domain_context}\n" if request.domain_context else "\n"
            prompt = f"{instruction}{context_part}\nQuestion: {request.question}\n\nAnswer:"
            
            # Generate response
            inference_start = time.time()
            
            outputs = self.generator(
                prompt,
                max_new_tokens=request.max_length,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                return_full_text=False,
                num_return_sequences=1
            )
            
            inference_time = time.time() - inference_start
            MODEL_INFERENCE_TIME.observe(inference_time)
            
            # Extract and clean response
            generated_text = outputs[0]['generated_text'].strip()
            
            # Calculate confidence (simple heuristic based on response length and coherence)
            confidence = self._calculate_confidence(generated_text, request.question)
            
            total_time = time.time() - start_time
            
            return GenerationResponse(
                response=generated_text,
                confidence=confidence,
                latency_ms=total_time * 1000,
                model_version=self.model_version
            )
            
        except Exception as e:
            self.logger.error(f"Generation error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
        
        finally:
            ACTIVE_REQUESTS.dec()
    
    def _calculate_confidence(self, response: str, question: str) -> float:
        """Calculate response confidence using simple heuristics"""
        if not response or len(response.strip()) < 10:
            return 0.1
        
        # Basic confidence calculation
        confidence = 0.5  # Base confidence
        
        # Length-based confidence
        if 50 <= len(response) <= 300:
            confidence += 0.2
        
        # Check for question-relevant terms
        question_words = set(question.lower().split())
        response_words = set(response.lower().split())
        overlap = len(question_words.intersection(response_words))
        
        if overlap > 0:
            confidence += min(0.3, overlap * 0.1)
        
        return min(1.0, confidence)
    
    def get_health_status(self) -> HealthResponse:
        """Get server health status"""
        gpu_available = torch.cuda.is_available()
        model_loaded = self.model is not None
        
        memory_info = {}
        if gpu_available:
            memory_info = {
                'gpu_memory_allocated': torch.cuda.memory_allocated(),
                'gpu_memory_reserved': torch.cuda.memory_reserved(),
                'gpu_memory_cached': torch.cuda.memory_cached()
            }
        
        return HealthResponse(
            status="healthy" if model_loaded else "loading",
            model_loaded=model_loaded,
            gpu_available=gpu_available,
            memory_usage=memory_info
        )

# Authentication
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)) -> Dict[str, Any]:
    """Verify JWT token"""
    try:
        secret_key = os.getenv('JWT_SECRET_KEY', 'default-secret-key')
        payload = jwt.decode(credentials.credentials, secret_key, algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

# Global model server instance
model_server = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global model_server
    
    # Startup
    config = app.state.config
    model_path = config.get('model_path', './models/fine-tuned-model')
    
    model_server = ModelServer(model_path, config)
    await model_server.load_model()
    
    yield
    
    # Shutdown
    if model_server:
        # Clean up resources
        if hasattr(model_server, 'model') and model_server.model:
            del model_server.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# FastAPI app
def create_app(config: Dict) -> FastAPI:
    app = FastAPI(
        title="Domain-Specific LLM API",
        description=f"Fine-tuned LLM for {config['domain']['topic']}",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # Store config in app state
    app.state.config = config
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    @app.post("/generate", response_model=GenerationResponse)
    async def generate_response(
        request: GenerationRequest,
        background_tasks: BackgroundTasks,
        user: Dict = Depends(verify_token)
    ):
        """Generate response using fine-tuned model"""
        start_time = time.time()
        
        try:
            REQUEST_COUNT.labels(endpoint="generate", status="success").inc()
            
            if not model_server or not model_server.model:
                raise HTTPException(status_code=503, detail="Model not loaded")
            
            response = await model_server.generate_response(request)
            
            # Log request for monitoring
            background_tasks.add_task(
                log_request, user.get('user_id'), request.question, response.response
            )
            
            return response
            
        except HTTPException:
            REQUEST_COUNT.labels(endpoint="generate", status="error").inc()
            raise
        except Exception as e:
            REQUEST_COUNT.labels(endpoint="generate", status="error").inc()
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            duration = time.time() - start_time
            REQUEST_DURATION.observe(duration)
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint"""
        if not model_server:
            raise HTTPException(status_code=503, detail="Model server not initialized")
        
        return model_server.get_health_status()
    
    @app.get("/metrics")
    async def get_metrics():
        """Prometheus metrics endpoint"""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
    
    @app.get("/model/info")
    async def model_info(user: Dict = Depends(verify_token)):
        """Get model information"""
        if not model_server:
            raise HTTPException(status_code=503, detail="Model server not initialized")
        
        return {
            "model_version": model_server.model_version,
            "base_model": config['model']['base_model'],
            "domain": config['domain']['topic'],
            "model_path": model_server.model_path,
            "supported_features": ["text-generation", "domain-qa"]
        }
    
    return app

def log_request(user_id: str, question: str, response: str):
    """Log request for monitoring and analysis"""
    logger = logging.getLogger(__name__)
    logger.info(f"Request logged - User: {user_id}, Question length: {len(question)}, Response length: {len(response)}")