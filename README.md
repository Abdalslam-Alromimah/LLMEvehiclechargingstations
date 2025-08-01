# LLM Fine-tuning Pipeline

A comprehensive end-to-end pipeline for collecting domain-specific data, fine-tuning small language models, and deploying them for production use.

## Features

- Data Collection: Web scraping and PDF extraction with layout preservation
- Data Processing: Cleaning, deduplication, and quality filtering
- Training Dataset Generation: LLM-powered QA pair generation
- Fine-tuning: Memory-efficient training with LoRA/QLoRA
- Evaluation: Comprehensive benchmarking with domain-specific metrics  
- Deployment: Production-ready API with monitoring and authentication
- Orchestration: Automated workflow with manual and scheduled triggers
- MLOps: CI/CD pipeline with experiment tracking

## Quick Start

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended)
- Docker (for deployment)
- OpenAI API key (for data augmentation)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd llm-pipeline
```

2. Run setup script:
```bash
python scripts/setup.py
```

3. Configure environment:
```bash
cp .env.template .env
# Edit .env with your API keys
```

4. Place your PDF documents in `data/pdfs/`

### Usage

#### Run Complete Pipeline
```bash
python main.py --config config/config.yaml
```

#### Run Specific Stages
```bash
# Data collection only
python main.py --config config/config.yaml --stage data_collection


python main.py --config config/config.yaml --stage data_processing

# Training only (requires processed data)
python main.py --config config/config.yaml --stage training

# Evaluation only (requires trained model)
python main.py --config config/config.yaml --stage evaluation
```

#### Deploy Model
```bash
# Using Docker Compose
docker-compose up -d

# Using Kubernetes
kubectl apply -f deployment/k8s/
```

## Configuration

The pipeline is configured through `config/config.yaml`. Key sections:

- domain: Target domain and use case
- data_sources: Web scraping and PDF extraction settings
- model: Base model and LoRA configuration
- training: Training hyperparameters
- deployment: API server configuration

## API Usage

Once deployed, the API provides endpoints for:

### Generate Response
```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the different types of EV charging connectors?",
    "max_length": 512,
    "temperature": 0.7
  }'
```

### Health Check
```bash
curl "http://localhost:8000/health"
```

### Metrics
```bash
curl "http://localhost:8000/metrics"
```

## Monitoring

- Prometheus: Metrics collection at `http://localhost:9090`
- Grafana: Dashboards at `http://localhost:3000` (admin/admin)
- Logs: Application logs in `logs/` directory

## Development

### Testing
```bash
pytest tests/
```

### Code Quality
```bash
black src/
flake8 src/
```

### Adding New Domains

1. Update `config/config.yaml` with domain-specific settings
2. Create domain-specific benchmark in `src/evaluation/benchmark_creator.py`
3. Add domain URLs in `src/orchestration/workflow.py`

## Architecture

The pipeline consists of modular components:

```
├── Data Collection (Web + PDF)
├── Data Processing (Clean + Deduplicate)  
├── Dataset Preparation (QA Generation)
├── Fine-tuning (LoRA/QLoRA)
├── Evaluation (Benchmarks + Metrics)
├── Deployment (API + Monitoring)
└── Orchestration (Workflow Management)
```

## Performance

Expected performance with default configuration:

- Training Time: 2-4 hours (7B model, single GPU)
- Inference Latency: <500ms (single request)
- Throughput: 10-20 requests/second
- Memory Usage: 12-16GB GPU memory (training), 6-8GB (inference)

## Troubleshooting

### Common Issues

1. CUDA Out of Memory: Reduce batch_size or use gradient checkpointing
2. Slow Training: Enable fp16, increase gradient_accumulation_steps
3. Poor Model Quality: Increase training data or adjust learning rate
4. API Errors: Check JWT token and model loading status

### Logs

Check logs in:
- `logs/pipeline.log`: Pipeline execution
- `logs/training.log`: Training progress  
- `logs/api.log`: API requests

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Run quality checks: `black`, `flake8`, `pytest`
5. Submit pull request

## License

MIT License - see LICENSE file for details