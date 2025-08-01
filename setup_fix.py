#!/usr/bin/env python3
"""Quick setup script to create missing modules and fix imports"""

import os
from pathlib import Path

def create_missing_modules():
    """Create missing module files"""
    
    # Create directory structure
    dirs_to_create = [
        "src/utils",
        "src/dataset_preparation", 
        "src/data_collection",
        "src/data_processing",
        "src/deployment",
        "src/evaluation",
        "src/orchestration",
        "src/training",
        "data/raw",
        "data/processed",
        "data/pdfs",
        "models",
        "results",
        "logs",
        "experiments"
    ]
    
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    # Create __init__.py files
    init_files = [
        "src/__init__.py",
        "src/utils/__init__.py", 
        "src/dataset_preparation/__init__.py",
        "src/data_collection/__init__.py",
        "src/data_processing/__init__.py",
        "src/deployment/__init__.py",
        "src/evaluation/__init__.py",
        "src/orchestration/__init__.py",
        "src/training/__init__.py"
    ]
    
    for init_file in init_files:
        Path(init_file).touch()
        print(f"Created: {init_file}")
    
    # Fix workflow.py import issue
    workflow_file = Path("src/orchestration/workflow.py")
    if workflow_file.exists():
        content = workflow_file.read_text()
        if "import os" not in content:
            # Add import at the top after existing imports
            lines = content.split('\n')
            import_line_idx = 0
            for i, line in enumerate(lines):
                if line.startswith('import ') or line.startswith('from '):
                    import_line_idx = i
            
            lines.insert(import_line_idx + 1, "import os")
            workflow_file.write_text('\n'.join(lines))
            print("Fixed import in workflow.py")
    
    print("Setup completed!")

if __name__ == "__main__":
    create_missing_modules()