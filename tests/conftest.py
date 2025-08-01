import pytest
import tempfile
import json
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

@pytest.fixture
def temp_config():
    """Create temporary configuration for testing"""
    config_data = {
        "domain": {
            "topic": "test domain",
            "use_case": "QA"
        },
        "data_sources": {
            "web_scraping": {"enabled": False},
            "pdf_extraction": {"enabled": False}
        },
        "model": {
            "base_model": "microsoft/DialoGPT-small",
            "max_length": 512,
            "lora_rank": 8
        },
        "training": {
            "batch_size": 1,
            "num_epochs": 1,
            "learning_rate": 1e-4
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml
        yaml.dump(config_data, f)
        return f.name

@pytest.fixture
def sample_qa_data():
    """Sample QA data for testing"""
    return [
        {
            "question": "What is test question 1?",
            "answer": "This is test answer 1",
            "context": "Test context 1",
            "metadata": {"category": "test"}
        },
        {
            "question": "What is test question 2?", 
            "answer": "This is test answer 2",
            "context": "Test context 2",
            "metadata": {"category": "test"}
        }
    ]

@pytest.fixture
def sample_documents():
    """Sample documents for testing"""
    return [
        {
            "content": "This is a test document with sufficient length to pass quality filters.",
            "metadata": {"source": "test"},
            "type": "test"
        },
        {
            "content": "Another test document with different content for deduplication testing.",
            "metadata": {"source": "test2"}, 
            "type": "test"
        }
    ]