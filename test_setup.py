# test_setup.py - Verify pipeline setup and dependencies
"""
Test script to verify that all components are working correctly
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported"""
    required_modules = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('datasets', 'Datasets'),
        ('peft', 'PEFT'),
        ('aiohttp', 'Aiohttp'),
        ('bs4', 'BeautifulSoup4'),
        ('fitz', 'PyMuPDF'),
        ('pdfplumber', 'PDFPlumber'),
        ('sklearn', 'Scikit-learn'),
        ('yaml', 'PyYAML'),
        ('fastapi', 'FastAPI'),
    ]
    
    print("Testing module imports...")
    missing_modules = []
    
    for module_name, display_name in required_modules:
        try:
            importlib.import_module(module_name)
            print(f"✓ {display_name}")
        except ImportError:
            print(f"✗ {display_name} - MISSING")
            missing_modules.append(display_name)
    
    if missing_modules:
        print(f"\nMissing modules: {', '.join(missing_modules)}")
        print("Install missing modules with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required modules are available!")
    return True

def test_project_structure():
    """Test if project structure is correct"""
    required_dirs = [
        "src",
        "src/utils",
        "src/orchestration",
        "src/data_collection",
        "src/data_processing",
        "src/dataset_preparation",
        "src/training",
        "src/evaluation",
        "src/deployment",
        "config",
        "data",
        "data/raw",
        "data/processed",
        "models",
        "results",
        "logs"
    ]
    
    print("\nTesting project structure...")
    missing_dirs = []
    
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} - MISSING")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\nMissing directories will be created automatically")
    
    print("\n✓ Project structure check completed!")
    return True

def test_config():
    """Test configuration loading"""
    print("\nTesting configuration loading...")
    
    try:
        # Add src to path
        src_path = Path(__file__).parent / "src"
        if str(src_path) not in sys.path:
            sys.path.insert(0, str(src_path))
        
        from src.utils.config import ConfigManager
        
        config_path = "config/config.yaml"
        if not Path(config_path).exists():
            print(f"✗ Configuration file not found: {config_path}")
            return False
        
        config_manager = ConfigManager(config_path)
        config = config_manager.get_config()
        
        print(f"✓ Configuration loaded successfully")
        print(f"  - Domain: {config.domain.get('topic', 'Not specified')}")
        print(f"  - Base model: {config.model.base_model}")
        print(f"  - Training epochs: {config.training.num_epochs}")
        
        return True
        
    except Exception as e:
        print(f"✗ Configuration loading failed: {str(e)}")
        return False

def test_gpu_availability():
    """Test GPU availability for training"""
    print("\nTesting GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✓ GPU available: {gpu_name} (Count: {gpu_count})")
            
            # Test memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  - GPU Memory: {gpu_memory:.1f} GB")
            
            if gpu_memory < 6:
                print("  ⚠ Warning: Limited GPU memory. Consider using smaller models or batch sizes.")
            
            return True
        else:
            print("✗ No GPU available - will use CPU (slower)")
            print("  Consider installing CUDA-compatible PyTorch for better performance")
            return False
            
    except Exception as e:
        print(f"✗ GPU test failed: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("=== LLM Pipeline Setup Verification ===\n")
    
    tests = [
        ("Module Imports", test_imports),
        ("Project Structure", test_project_structure),
        ("Configuration", test_config),
        ("GPU Availability", test_gpu_availability),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with error: {str(e)}")
            results.append((test_name, False))
        
        print("-" * 50)
    
    # Summary
    print("\n=== TEST SUMMARY ===")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your pipeline is ready to run.")
        print("\nNext steps:")
        print("1. Set OPENAI_API_KEY environment variable (for QA generation)")
        print("2. Add PDF files to ./data/pdfs/ directory (optional)")
        print("3. Run: python main.py --config config/config.yaml --stage data_collection")
    else:
        print(f"\n⚠ {total - passed} test(s) failed. Please address the issues above.")

if __name__ == "__main__":
    main()