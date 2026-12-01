"""Test model loading and basic functionality"""

import sys
print("Testing Alzheimer's MRI Detector components...\n")

# Test 1: Import config
print("[1/5] Testing config imports...")
try:
    from config import MODEL_ID, LABELS, DEFAULT_TEMPERATURE
    print(f"  ✓ Model ID: {MODEL_ID}")
    print(f"  ✓ Labels: {LABELS}")
    print(f"  ✓ Default temperature: {DEFAULT_TEMPERATURE}")
    assert len(LABELS) == 4, "Should have 4 classes"
    print("  ✓ Config validated")
except Exception as e:
    print(f"  ✗ Config import failed: {e}")
    sys.exit(1)

# Test 2: Import gradcam_utils
print("\n[2/5] Testing gradcam_utils imports...")
try:
    from gradcam_utils import reshape_transform, generate_gradcam, overlay_heatmap
    print("  ✓ reshape_transform imported")
    print("  ✓ generate_gradcam imported")
    print("  ✓ overlay_heatmap imported")
except Exception as e:
    print(f"  ✗ Gradcam utils import failed: {e}")
    sys.exit(1)

# Test 3: Test dependencies
print("\n[3/5] Testing core dependencies...")
try:
    import torch
    print(f"  ✓ PyTorch {torch.__version__}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  ✓ Device: {device}")
    
    from transformers import ViTForImageClassification, ViTImageProcessor
    print("  ✓ Transformers imported")
    
    from PIL import Image
    print("  ✓ PIL imported")
    
    import numpy as np
    print(f"  ✓ NumPy {np.__version__}")
    
except Exception as e:
    print(f"  ✗ Dependency check failed: {e}")
    sys.exit(1)

# Test 4: Test model loading
print("\n[4/5] Testing model download/loading (this may take a while on first run)...")
try:
    print(f"  → Downloading/loading model: {MODEL_ID}")
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    print(f"  ✓ Model loaded successfully")
    
    # Check model output dimensions
    num_labels = model.config.num_labels
    print(f"  ✓ Model has {num_labels} output labels")
    
    if num_labels != len(LABELS):
        print(f"  ⚠ Warning: Model outputs {num_labels} but config has {len(LABELS)} labels")
    
    try:
        processor = ViTImageProcessor.from_pretrained(MODEL_ID)
        print(f"  ✓ Processor loaded from model repo")
    except:
        processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
        print(f"  ✓ Processor loaded from fallback (google/vit-base-patch16-224-in21k)")
    
except Exception as e:
    print(f"  ✗ Model loading failed: {e}")
    sys.exit(1)

# Test 5: Test basic inference with dummy data
print("\n[5/5] Testing inference with dummy image...")
try:
    import numpy as np
    from PIL import Image
    import torch.nn.functional as F
    
    # Create dummy MRI-like image (grayscale brain)
    dummy_img = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)
    image = Image.fromarray(dummy_img)
    
    # Process and predict
    model.eval()
    model.to(device)
    
    inputs = processor(images=image, return_tensors="pt")
    input_tensor = inputs['pixel_values'].to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
        pred_class = torch.argmax(probs, dim=-1).item()
    
    print(f"  ✓ Inference successful")
    print(f"  ✓ Predicted class: {LABELS[pred_class]}")
    print(f"  ✓ Probabilities: {[f'{p:.3f}' for p in probs[0].cpu().numpy()]}")
    
except Exception as e:
    print(f"  ✗ Inference test failed: {e}")
    sys.exit(1)

# Success
print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nThe application is ready to use:")
print("  → Run: streamlit run app.py")
print("  → Access: http://localhost:8501")
print("\nFirst model download: ~340 MB from Hugging Face")
print("="*60)
