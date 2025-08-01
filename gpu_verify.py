#!/usr/bin/env python3
"""
GPU and CUDA Verification Script
Checks if PyTorch can detect and use GPU after CUDA installation
"""

import torch
import platform
import sys

def check_gpu_setup():
    """Comprehensive GPU and CUDA setup verification"""
    
    print("=== GPU and CUDA Verification ===")
    print(f"Python Version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch Version: {torch.__version__}")
    print("-" * 50)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        # List all available GPUs
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # Test GPU computation
        try:
            print("\nTesting GPU computation...")
            device = torch.device('cuda')
            x = torch.randn(1000, 1000, device=device)
            y = torch.randn(1000, 1000, device=device)
            z = torch.mm(x, y)
            print("✓ GPU computation test passed!")
            
            # Memory usage
            allocated = torch.cuda.memory_allocated() / 1024**2
            cached = torch.cuda.memory_reserved() / 1024**2
            print(f"GPU Memory - Allocated: {allocated:.1f} MB, Cached: {cached:.1f} MB")
            
        except Exception as e:
            print(f"✗ GPU computation test failed: {e}")
    
    else:
        print("Reasons CUDA might not be available:")
        print("1. No NVIDIA GPU detected")
        print("2. CUDA drivers not installed")
        print("3. PyTorch not compiled with CUDA support")
        print("4. CUDA version mismatch")
    
    print("-" * 50)
    
    # Check if MPS (Apple Silicon) is available
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("MPS (Apple Silicon) Available: True")
        try:
            device = torch.device('mps')
            x = torch.randn(100, 100, device=device)
            print("✓ MPS computation test passed!")
        except Exception as e:
            print(f"✗ MPS computation test failed: {e}")
    
    # Recommended device
    if cuda_available:
        recommended_device = "cuda"
        performance_note = "🚀 Excellent! GPU acceleration available"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        recommended_device = "mps"
        performance_note = "⚡ Good! Apple Silicon acceleration available"
    else:
        recommended_device = "cpu"
        performance_note = "🐌 CPU only - training will be slower"
    
    print(f"\nRecommended Device: {recommended_device}")
    print(f"Performance: {performance_note}")
    
    return cuda_available

def test_model_loading():
    """Test loading and running a small model"""
    print("\n=== Model Loading Test ===")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        
        # Test loading a small model
        model_name = "microsoft/DialoGPT-small"  # Smaller than medium for testing
        print(f"Loading tokenizer and model: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        # Move to appropriate device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        print(f"Model loaded successfully on {device}")
        
        # Test tokenization and inference
        text = "Hello, how are you?"
        inputs = tokenizer(text, return_tensors='pt').to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print("✓ Model inference test passed!")
        
        # Memory usage if on GPU
        if device.type == 'cuda':
            allocated = torch.cuda.memory_allocated() / 1024**2
            print(f"GPU Memory after model loading: {allocated:.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"✗ Model loading test failed: {e}")
        return False

if __name__ == "__main__":
    gpu_available = check_gpu_setup()
    model_test_passed = test_model_loading()
    
    print("\n=== Summary ===")
    print(f"GPU Available: {'✓' if gpu_available else '✗'}")
    print(f"Model Test: {'✓' if model_test_passed else '✗'}")
    
    if gpu_available and model_test_passed:
        print("🎉 Your setup is ready for GPU-accelerated training!")
    elif model_test_passed:
        print("✅ Your setup is ready for CPU training!")
    else:
        print("⚠️  Some issues detected. Check the error messages above.")