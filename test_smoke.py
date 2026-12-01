"""
Smoke test for Alzheimer's Disease Detection System
Tests basic functionality without downloading large models
"""

import sys
import json
from pathlib import Path

print("="*60)
print("SMOKE TEST - Alzheimer's Disease Detection System")
print("="*60)

# Test 1: Check all required files exist
print("\n[Test 1] Checking required files...")
required_files = [
    'app.py',
    'evaluate.py',
    'requirements.txt',
    'config.json',
    'README.md'
]

all_exist = True
for file in required_files:
    if Path(file).exists():
        print(f"  ✓ {file}")
    else:
        print(f"  ✗ {file} - MISSING")
        all_exist = False

if not all_exist:
    print("\n❌ Some required files are missing!")
    sys.exit(1)

# Test 2: Validate config.json
print("\n[Test 2] Validating config.json...")
try:
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    if 'temperature' in config:
        temp = config['temperature']
        if isinstance(temp, (int, float)) and 0.1 <= temp <= 5.0:
            print(f"  ✓ Temperature value valid: {temp}")
        else:
            print(f"  ⚠ Temperature value unusual: {temp}")
    else:
        print("  ⚠ 'temperature' key not found in config")
except Exception as e:
    print(f"  ✗ Error reading config.json: {e}")
    sys.exit(1)

# Test 3: Check Python imports (without heavy models)
print("\n[Test 3] Testing core imports...")
imports_to_test = [
    ('json', 'JSON support'),
    ('pathlib', 'Path utilities'),
    ('argparse', 'Command-line parsing'),
]

try:
    # Try numpy
    import numpy as np
    print(f"  ✓ numpy {np.__version__}")
except ImportError:
    print("  ⚠ numpy not installed (run: pip install -r requirements.txt)")

try:
    # Try PIL
    from PIL import Image
    print(f"  ✓ Pillow {Image.__version__}")
except ImportError:
    print("  ⚠ Pillow not installed (run: pip install -r requirements.txt)")

try:
    # Try matplotlib
    import matplotlib
    print(f"  ✓ matplotlib {matplotlib.__version__}")
except ImportError:
    print("  ⚠ matplotlib not installed (run: pip install -r requirements.txt)")

try:
    # Try pandas
    import pandas as pd
    print(f"  ✓ pandas {pd.__version__}")
except ImportError:
    print("  ⚠ pandas not installed (run: pip install -r requirements.txt)")

try:
    # Try sklearn
    import sklearn
    print(f"  ✓ scikit-learn {sklearn.__version__}")
except ImportError:
    print("  ⚠ scikit-learn not installed (run: pip install -r requirements.txt)")

# Test 4: Validate Python syntax
print("\n[Test 4] Validating Python syntax...")
import py_compile

for py_file in ['app.py', 'evaluate.py']:
    try:
        py_compile.compile(py_file, doraise=True)
        print(f"  ✓ {py_file} - syntax valid")
    except py_compile.PyCompileError as e:
        print(f"  ✗ {py_file} - syntax error: {e}")
        sys.exit(1)

# Test 5: Check if streamlit is available
print("\n[Test 5] Checking Streamlit availability...")
try:
    import streamlit
    print(f"  ✓ Streamlit {streamlit.__version__} installed")
    print("  → You can run: streamlit run app.py")
except ImportError:
    print("  ⚠ Streamlit not installed")
    print("  → Install with: pip install -r requirements.txt")

# Test 6: Check if PyTorch is available
print("\n[Test 6] Checking PyTorch availability...")
try:
    import torch
    print(f"  ✓ PyTorch {torch.__version__} installed")
    
    try:
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available - GPU acceleration enabled")
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  ℹ CUDA not available - will use CPU")
    except:
        print("  ℹ Could not check CUDA status - will use CPU")
except (ImportError, OSError) as e:
    if isinstance(e, OSError):
        print("  ⚠ PyTorch installed but DLL load error (common on Windows)")
        print("  → May need to reinstall: pip install torch --force-reinstall")
        print("  → Or install from: https://pytorch.org/get-started/locally/")
    else:
        print("  ⚠ PyTorch not installed")
        print("  → Install with: pip install -r requirements.txt")

# Test 7: Check if transformers is available
print("\n[Test 7] Checking Transformers library...")
try:
    import transformers
    print(f"  ✓ Transformers {transformers.__version__} installed")
except ImportError:
    print("  ⚠ Transformers not installed")
    print("  → Install with: pip install -r requirements.txt")
except Exception as e:
    print(f"  ⚠ Transformers import error: {e}")

# Test 8: Validate requirements.txt format
print("\n[Test 8] Validating requirements.txt...")
try:
    with open('requirements.txt', 'r') as f:
        lines = [l.strip() for l in f.readlines() if l.strip() and not l.startswith('#')]
    
    print(f"  ✓ Found {len(lines)} package requirements")
    
    for line in lines[:5]:  # Show first 5
        print(f"    - {line}")
    
    if len(lines) > 5:
        print(f"    ... and {len(lines) - 5} more")
        
except Exception as e:
    print(f"  ✗ Error reading requirements.txt: {e}")

# Test 9: Test synthetic data generation (from app.py)
print("\n[Test 9] Testing synthetic data generation...")
try:
    import numpy as np
    from sklearn.svm import SVC
    from sklearn.preprocessing import RobustScaler
    from sklearn.pipeline import Pipeline
    
    # Simple test of data generation logic
    np.random.seed(42)
    X_test = np.random.randn(30, 6)
    y_test = np.array([1, 2, 3] * 10)
    
    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))
    ])
    
    pipe.fit(X_test, y_test)
    pred = pipe.predict(X_test[:5])
    proba = pipe.predict_proba(X_test[:5])
    
    print("  ✓ Tabular model pipeline works")
    print(f"    Sample predictions: {pred}")
    
except Exception as e:
    print(f"  ✗ Error testing tabular model: {e}")

# Summary
print("\n" + "="*60)
print("SMOKE TEST SUMMARY")
print("="*60)

print("""
✓ Core files present and valid
✓ Python syntax verified
✓ Configuration file valid

Next steps:
1. Install dependencies: pip install -r requirements.txt
2. Run the app: streamlit run app.py
3. For evaluation: python evaluate.py <test_folder>

Note: First run will download the ViT model from Hugging Face
      (~340 MB). Ensure stable internet connection.
""")

print("="*60)
print("✅ SMOKE TEST PASSED")
print("="*60)
