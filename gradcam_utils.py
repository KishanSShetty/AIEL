"""Grad-CAM utilities for Vision Transformer models"""

import torch
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def reshape_transform(tensor, height=14, width=14):
    """
    Reshape ViT output for Grad-CAM.
    
    Args:
        tensor: Output tensor from ViT layer
        height: Height of feature map (default 14 for 224x224 input with patch size 16)
        width: Width of feature map (default 14 for 224x224 input with patch size 16)
    
    Returns:
        Reshaped tensor suitable for Grad-CAM
    """
    # Remove CLS token (first token) and reshape
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    
    # Bring channels to first dimension: (batch, height, width, channels) -> (batch, channels, height, width)
    result = result.transpose(2, 3).transpose(1, 2)
    
    return result


def generate_gradcam(model, processor, image, target_class, device):
    """
    Generate Grad-CAM heatmap for a given image and target class.
    
    Args:
        model: ViT model for image classification
        processor: Image processor for the model
        image: PIL Image to analyze
        target_class: Target class index for Grad-CAM
        device: torch device (cuda or cpu)
    
    Returns:
        numpy array: Grad-CAM heatmap (HxW)
    """
    # Process image
    inputs = processor(images=image, return_tensors="pt")
    input_tensor = inputs['pixel_values'].to(device)
    
    # Set up Grad-CAM targeting the last layer norm of final encoder block
    target_layers = [model.vit.encoder.layer[-1].layernorm_after]
    
    cam = GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_transform,
        use_cuda=(device.type == 'cuda')
    )
    
    # Generate CAM for target class
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    
    # Return first (and only) result
    return grayscale_cam[0, :]


def overlay_heatmap(image, heatmap, alpha=0.4, img_size=224):
    """
    Create overlay of Grad-CAM heatmap on original image.
    
    Args:
        image: PIL Image (original)
        heatmap: Grad-CAM heatmap array
        alpha: Transparency of heatmap overlay (0=transparent, 1=opaque)
        img_size: Size to resize image to (default 224)
    
    Returns:
        tuple: (visualization array, resized image)
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize image to match ViT input
    image_resized = image.resize((img_size, img_size))
    img_array = np.array(image_resized) / 255.0
    
    # Resize heatmap to match image
    import cv2
    heatmap_resized = cv2.resize(heatmap, (img_size, img_size))
    
    # Create overlay using show_cam_on_image
    visualization = show_cam_on_image(img_array, heatmap_resized, use_rgb=True)
    
    return visualization, image_resized
