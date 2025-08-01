# gpu_diagnostic.py - Comprehensive GPU and CUDA diagnostic
"""
Diagnostic script to identify GPU and CUDA issues
"""

import sys
import subprocess
import platform

def check_nvidia_gpu():
    """Check if NVIDIA GPU is present"""
    print("=== NVIDIA GPU Detection ===")
    
    try:
        # Try nvidia-smi command
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ NVIDIA GPU detected!")
            print("nvidia-smi output:")
            print(result.stdout)
            return True
        else:
            print("✗ nvidia-smi command failed")
            print("Error:", result.stderr)
            return False
            
    except FileNotFoundError:
        print("✗ nvidia-smi command not found")
        print("This usually means NVIDIA drivers are not installed")
        return False
    except subprocess.TimeoutExpired:
        print("✗ nvidia-smi command timed out")
        return False
    except Exception as e:
        print(f"✗ Error running nvidia-smi: {e}")
        return False

def check_cuda_installation():
    """Check CUDA installation"""
    print("\n=== CUDA Installation Check ===")