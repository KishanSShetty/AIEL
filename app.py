"""
Alzheimer's MRI Detector - Streamlit Application

Research demo for brain MRI classification using Vision Transformer with Grad-CAM visualization.
"""

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from config import MODEL_ID, LABELS, DEFAULT_TEMPERATURE
from gradcam_utils import generate_gradcam, overlay_heatmap


# ═══════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════

@st.cache_resource
def load_model():
    """Load ViT model and processor with caching"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.to(device)
    model.eval()
    
    # Try to load processor from model repo, fallback to base ViT
    try:
        processor = ViTImageProcessor.from_pretrained(MODEL_ID)
        processor_source = MODEL_ID
    except Exception:
        processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
        processor_source = "google/vit-base-patch16-224-in21k"
    
    print(f"[INFO] Using processor from: {processor_source}")
    
    return model, processor, device, processor_source


# ═══════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════

def predict_with_gradcam(model, processor, image, device, temperature=1.0):
    """
    Perform prediction with Grad-CAM visualization.
    
    Args:
        model: ViT classification model
        processor: Image processor
        image: PIL Image
        device: torch device
        temperature: Temperature scaling factor
    
    Returns:
        tuple: (predicted_class, probabilities, heatmap)
    """
    # Process image
    inputs = processor(images=image, return_tensors="pt")
    input_tensor = inputs['pixel_values'].to(device)
    
    # Get predictions
    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs.logits
        
        # Apply temperature scaling
        scaled_logits = logits / temperature
        probabilities = F.softmax(scaled_logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        probs = probabilities[0].cpu().numpy()
    
    # Generate Grad-CAM heatmap
    heatmap = generate_gradcam(model, processor, image, predicted_class, device)
    
    return predicted_class, probs, heatmap


# ═══════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════

def plot_probabilities(probs, labels):
    """Create horizontal bar chart of class probabilities"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Color the highest probability bar differently
    colors = ['#ff6b6b' if p == max(probs) else '#4ecdc4' for p in probs]
    
    bars = ax.barh(labels, probs, color=colors)
    ax.set_xlabel('Probability', fontsize=12)
    ax.set_title('Class Probabilities', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    
    # Add value labels on bars
    for bar, prob in zip(bars, probs):
        ax.text(prob + 0.02, bar.get_y() + bar.get_height()/2, 
                f'{prob:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Alzheimer's MRI Detector",
        page_icon="🧠",
        layout="wide"
    )
    
    # Banner warning
    st.markdown("""
        <div style="background-color: #fff3cd; padding: 15px; border-radius: 5px; 
                    border-left: 5px solid #ffc107; margin-bottom: 20px;">
            <strong>⚠️ Research demo only. Not a medical device. Not for diagnosis.</strong>
        </div>
    """, unsafe_allow_html=True)
    
    st.title("🧠 Alzheimer's MRI Detector")
    st.markdown("Upload a brain MRI image for Alzheimer's disease classification with Grad-CAM visualization")
    
    # Load model
    with st.spinner("Loading model..."):
        model, processor, device, processor_source = load_model()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # File uploader
    uploaded_file = st.sidebar.file_uploader(
        "Upload MRI Image",
        type=["jpg", "jpeg", "png"],
        help="Upload a brain MRI scan image"
    )
    
    # Confidence threshold
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="Warning shown when top probability is below this threshold"
    )
    
    # Temperature scaling
    temperature = st.sidebar.number_input(
        "Temperature (T)",
        min_value=0.1,
        max_value=5.0,
        value=DEFAULT_TEMPERATURE,
        step=0.1,
        help="Temperature scaling for probability calibration (1.0 = no scaling)"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Device:** {device.type.upper()}")
    st.sidebar.markdown(f"**Model:** {MODEL_ID.split('/')[-1]}")
    st.sidebar.info(f"**Processor:** {processor_source.split('/')[-1]}")
    
    # Main content
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file)
        
        # Display original image and Grad-CAM side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📷 Original Image")
            st.image(image, use_container_width=True)
        
        # Perform prediction
        with st.spinner("Analyzing image..."):
            predicted_class, probs, heatmap = predict_with_gradcam(
                model, processor, image, device, temperature
            )
            visualization, image_resized = overlay_heatmap(image, heatmap, alpha=0.4)
        
        with col2:
            st.subheader("🔥 Grad-CAM Heatmap")
            st.image(visualization, use_container_width=True)
        
        # Prediction results
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        
        predicted_label = LABELS[predicted_class]
        max_prob = probs[predicted_class]
        
        # Show prediction summary
        col_pred1, col_pred2, col_pred3 = st.columns([2, 1, 1])
        
        with col_pred1:
            st.markdown(f"### Predicted Class: **{predicted_label}**")
        
        with col_pred2:
            st.metric("Confidence", f"{max_prob:.1%}")
        
        with col_pred3:
            if max_prob < confidence_threshold:
                st.warning("⚠️ Low Confidence")
            else:
                st.success("✓ High Confidence")
        
        # Low confidence warning
        if max_prob < confidence_threshold:
            st.warning(
                f"⚠️ **Low Confidence Warning**: The model's confidence ({max_prob:.1%}) "
                f"is below the threshold ({confidence_threshold:.1%}). "
                "Results should be interpreted with caution."
            )
        
        # Probability distribution chart
        st.subheader("📈 Class Probability Distribution")
        fig = plot_probabilities(probs, LABELS)
        st.pyplot(fig)
        
        # Detailed probabilities table
        with st.expander("🔍 View Detailed Probabilities"):
            prob_data = {
                "Class": LABELS,
                "Probability": [f"{p:.4f}" for p in probs],
                "Percentage": [f"{p*100:.2f}%" for p in probs]
            }
            st.table(prob_data)
    
    else:
        # No image uploaded - show instructions
        st.info("👈 Please upload an MRI image from the sidebar to begin analysis")
        
        st.markdown("""
        ### 📖 How to Use
        
        1. **Upload** a brain MRI scan image (JPG or PNG format) using the sidebar
        2. **Adjust** the confidence threshold if needed
        3. **Modify** temperature scaling for probability calibration:
           - T = 1.0: No scaling (default)
           - T > 1.0: Softer probabilities (less confident)
           - T < 1.0: Sharper probabilities (more confident)
        4. **View** the prediction results and Grad-CAM visualization
        
        ### 🎯 About the Model
        
        - **Architecture**: Vision Transformer (ViT) fine-tuned on OASIS MRI dataset
        - **Classes**: 
          - Mild Dementia
          - Moderate Dementia
          - Non Demented
          - Very mild Dementia
        - **Visualization**: Grad-CAM heatmap highlights regions the model focuses on for prediction
        
        ### ⚠️ Important Notes
        
        - This is a **research demonstration only**
        - **Not validated for clinical use**
        - Results should **not be used for medical diagnosis**
        - Always consult qualified healthcare professionals for medical advice
        
        ### 🔬 Technical Details
        
        - **Model Source**: Hugging Face (`{MODEL_ID}`)
        - **Grad-CAM Target**: Last LayerNorm of final ViT encoder block
        - **Temperature Scaling**: Adjustable probability calibration
        - **Device**: Automatic GPU detection (falls back to CPU)
        """)


if __name__ == "__main__":
    main()
