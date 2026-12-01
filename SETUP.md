# Alzheimer's MRI Detector - Setup Guide

## Files Created

### Core Application Files
- **config.py**: Configuration constants (MODEL_ID, LABELS, DEFAULT_TEMPERATURE)
- **app.py**: Main Streamlit application with UI and prediction logic
- **gradcam_utils.py**: Grad-CAM implementation for ViT models
- **requirements.txt**: Python package dependencies

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

The app will:
- Automatically download the model on first run (~340 MB from Hugging Face)
- Open in your browser at http://localhost:8501
- Use GPU if available, otherwise CPU

## Configuration

### Model & Labels (config.py)
```python
MODEL_ID = "fawadkhan/ViT_FineTuned_on_ImagesOASIS"
LABELS = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"]
DEFAULT_TEMPERATURE = 1.0
```

**Note**: Do not modify the LABELS order as it corresponds to model output indices.

### Temperature Scaling
Adjustable in the app sidebar:
- **T = 1.0**: No scaling (default)
- **T > 1.0**: Softer probabilities (more uncertain)
- **T < 1.0**: Sharper probabilities (more confident)

## Features

### MRI Image Classification
- Upload brain MRI images (JPG/PNG)
- Get predicted Alzheimer's stage
- View class probabilities with bar chart

### Grad-CAM Visualization
- Heatmap overlay showing model attention regions
- Targets last LayerNorm of final ViT encoder block
- Helps interpret model decisions

### Confidence Warnings
- Adjustable threshold (default: 0.6)
- Alerts when prediction confidence is low
- Encourages cautious interpretation

## Technical Details

### Architecture
- **Model**: Vision Transformer (ViT) fine-tuned on OASIS dataset
- **Input**: RGB images (auto-resized to 224×224)
- **Processor**: Auto-detected from model repo, fallback to base ViT

### Grad-CAM Implementation
- Uses pytorch-grad-cam library
- Custom reshape_transform for ViT architecture
- Removes CLS token and reshapes spatial features

### Dependencies
- streamlit: Web UI framework
- torch/transformers: Deep learning and model loading
- grad-cam: Visualization library
- opencv-python: Image processing
- matplotlib: Plotting

## Troubleshooting

### Model Download Issues
- Requires stable internet connection
- Model auto-downloads on first run
- Check Hugging Face status if download fails

### GPU Not Detected
- App automatically falls back to CPU
- Check CUDA installation if GPU should be available
- CPU inference is slower but functional

### PyTorch DLL Errors (Windows)
If you see DLL loading errors:
```bash
pip install torch --force-reinstall
```
Or install from: https://pytorch.org/get-started/locally/

### Port Already in Use
```bash
streamlit run app.py --server.port 8502
```

## Important Disclaimer

⚠️ **Research demo only. Not a medical device. Not for clinical diagnosis.**

This application is for:
- Educational purposes
- Research demonstrations
- ML deployment pattern examples

This application is NOT for:
- Clinical diagnosis
- Medical decision-making
- Patient treatment planning

Always consult qualified healthcare professionals for medical advice.

## Next Steps

After setup:
1. Test with sample MRI images
2. Adjust temperature scaling to observe calibration effects
3. Experiment with confidence thresholds
4. Review Grad-CAM visualizations to understand model focus

For evaluation scripts and documentation, see the eval/ and docs/ folders maintained by other agents.
