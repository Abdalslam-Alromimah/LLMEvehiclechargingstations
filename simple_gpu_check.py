# simple_gpu_check.py - Basic GPU diagnostic
import sys
import platform

def main():
    print("=== Simple GPU Diagnostic ===")
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.system()} {platform.release()}")
    
    # Test 1: Basic torch import
    print("\n1. Testing PyTorch import...")
    try:
        import torch
        print(f"   ✓ PyTorch version: {torch.__version__}")
    except Exception as e:
        print(f"   ✗ PyTorch import failed: {e}")
        return
    
    # Test 2: CUDA availability
    print("\n2. Testing CUDA availability...")
    try:
        cuda_available = torch.cuda.is_available()
        print(f"   CUDA available: {cuda_available}")
        
        if cuda_available:
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("   No CUDA GPU detected")
            
    except Exception as e:
        print(f"   ✗ CUDA check failed: {e}")
    
    # Test 3: Try nvidia-smi
    print("\n3. Testing nvidia-smi command...")
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("   ✓ nvidia-smi works:")
            # Show just first few lines
            lines = result.stdout.split('\n')[:10]
            for line in lines:
                if line.strip():
                    print(f"   {line}")
        else:
            print("   ✗ nvidia-smi failed")
    except FileNotFoundError:
        print("   ✗ nvidia-smi not found (no NVIDIA drivers)")
    except Exception as e:
        print(f"   ✗ nvidia-smi error: {e}")
    
    # Test 4: Simple tensor operation
    print("\n4. Testing tensor operations...")
    try:
        # CPU tensor
        x = torch.randn(2, 2)
        print(f"   ✓ CPU tensor created: shape {x.shape}")
        
        # Try GPU tensor if available
        if torch.cuda.is_available():
            try:
                x_gpu = x.cuda()
                print(f"   ✓ GPU tensor created: {x_gpu.device}")
            except Exception as e:
                print(f"   ✗ GPU tensor failed: {e}")
        else:
            print("   - Skipping GPU tensor (no CUDA)")
            
    except Exception as e:
        print(f"   ✗ Tensor operations failed: {e}")

if __name__ == "__main__":
    main()