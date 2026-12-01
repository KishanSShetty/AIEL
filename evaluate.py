"""
Evaluation script for Alzheimer's MRI Classification Model

Usage:
    python evaluate.py <image_folder>

Expected folder structure:
    image_folder/
        Mild Dementia/*.jpg
        Moderate Dementia/*.jpg
        Non Demented/*.jpg
        Very mild Dementia/*.jpg
"""

import sys
import os
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from tqdm import tqdm

from config import MODEL_ID, FALLBACK_PROCESSOR_ID, LABELS, DEFAULT_TEMPERATURE

# Model configuration
MODEL_NAME = MODEL_ID
CLASS_NAMES = {idx: label for idx, label in enumerate(LABELS)}

# Temperature scaling (loaded from config.json / config.py)
TEMPERATURE = DEFAULT_TEMPERATURE


def calculate_ece(y_true, y_probs, n_bins=10):
    """
    Calculate Expected Calibration Error (ECE)
    
    Args:
        y_true: True labels
        y_probs: Predicted probabilities (max probability for predicted class)
        n_bins: Number of bins for calibration
    
    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = np.logical_and(y_probs > bin_lower, y_probs <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            # Accuracy in this bin
            accuracy_in_bin = np.mean(y_true[in_bin])
            # Average confidence in this bin
            avg_confidence_in_bin = np.mean(y_probs[in_bin])
            # ECE contribution
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def load_model():
    """Load the ViT model and processor"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading model...")
    model = ViTForImageClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    
    # Try to load processor from model repo, fallback to base ViT
    try:
        processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
        processor_source = MODEL_NAME
    except Exception:
        processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
        processor_source = "google/vit-base-patch16-224-in21k"
    
    print(f"Using processor from: {processor_source}")
    
    return model, processor, device


def predict_image(model, processor, image_path, device, temperature=1.0):
    """Predict class for a single image"""
    try:
        image = Image.open(image_path).convert('RGB')
        inputs = processor(images=image, return_tensors="pt")
        input_tensor = inputs['pixel_values'].to(device)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            logits = outputs.logits
            
            # Apply temperature scaling
            scaled_logits = logits / temperature
            probabilities = F.softmax(scaled_logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            probs = probabilities[0].cpu().numpy()
        
        return predicted_class, probs
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None, None


def load_dataset_from_folder(folder_path):
    """
    Load images from folder structure
    
    Expected structure:
        folder/
            ClassName1/*.jpg
            ClassName2/*.jpg
            ...
    """
    folder_path = Path(folder_path)
    
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    
    # Get subdirectories (class names)
    class_folders = [d for d in folder_path.iterdir() if d.is_dir()]
    
    if not class_folders:
        raise ValueError(f"No subdirectories found in {folder_path}")
    
    # Map folder names to model class indices
    folder_to_class = {}
    class_name_to_idx = {v: k for k, v in CLASS_NAMES.items()}
    
    for folder in class_folders:
        folder_name = folder.name
        if folder_name in class_name_to_idx:
            folder_to_class[folder] = class_name_to_idx[folder_name]
        else:
            raise ValueError(
                f"Folder name '{folder_name}' does not match any model class. "
                f"Expected one of: {list(CLASS_NAMES.values())}"
            )
    
    # Collect all images
    image_paths = []
    labels = []
    
    for folder, class_idx in folder_to_class.items():
        images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
        
        if not images:
            print(f"Warning: No images found in {folder}")
            continue
        
        for img_path in images:
            image_paths.append(img_path)
            labels.append(class_idx)
    
    if not image_paths:
        raise ValueError("No images found in any class folder")
    
    print(f"\nDataset loaded:")
    print(f"Total images: {len(image_paths)}")
    for class_idx, class_name in CLASS_NAMES.items():
        count = labels.count(class_idx)
        print(f"  {class_name}: {count}")
    
    return image_paths, labels


def evaluate_model(model, processor, device, image_paths, true_labels, temperature=1.0):
    """Evaluate model on a dataset"""
    predictions = []
    all_probs = []
    max_probs = []
    
    print("\nEvaluating model...")
    for img_path, true_label in tqdm(zip(image_paths, true_labels), total=len(image_paths)):
        pred_class, probs = predict_image(model, processor, img_path, device, temperature)
        
        if pred_class is not None:
            predictions.append(pred_class)
            all_probs.append(probs)
            max_probs.append(np.max(probs))
        else:
            # Handle failed predictions
            predictions.append(-1)
            all_probs.append(np.zeros(len(CLASS_NAMES)))
            max_probs.append(0.0)
    
    predictions = np.array(predictions)
    all_probs = np.array(all_probs)
    max_probs = np.array(max_probs)
    true_labels = np.array(true_labels)
    
    # Remove failed predictions
    valid_mask = predictions != -1
    predictions = predictions[valid_mask]
    true_labels = true_labels[valid_mask]
    max_probs = max_probs[valid_mask]
    
    return predictions, true_labels, all_probs[valid_mask], max_probs


def print_metrics(true_labels, predictions, max_probs):
    """Print evaluation metrics"""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    # Overall accuracy
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predictions, labels=list(CLASS_NAMES.keys()), zero_division=0
    )
    
    print("\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 60)
    
    for i, class_name in CLASS_NAMES.items():
        print(f"{class_name:<20} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {support[i]:<10.0f}")
    
    print("-" * 60)
    print(f"{'Macro Average':<20} {np.mean(precision):<12.4f} {np.mean(recall):<12.4f} {np.mean(f1):<12.4f} {np.sum(support):<10.0f}")
    print(f"{'Weighted Average':<20} {np.average(precision, weights=support):<12.4f} {np.average(recall, weights=support):<12.4f} {np.average(f1, weights=support):<12.4f} {np.sum(support):<10.0f}")
    
    # ECE calculation
    correct_predictions = (true_labels == predictions).astype(float)
    ece = calculate_ece(correct_predictions, max_probs)
    print(f"\nExpected Calibration Error (ECE): {ece:.4f}")
    
    return accuracy, precision, recall, f1, support, ece


def plot_confusion_matrix(true_labels, predictions, save_path="confusion_matrix.png"):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(true_labels, predictions, labels=list(CLASS_NAMES.keys()))
    
    # Normalize confusion matrix safely (avoid NaN if a class has 0 samples)
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.divide(
        cm.astype("float"), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    )
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=CLASS_NAMES.values(),
                yticklabels=CLASS_NAMES.values())
    ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('True Label', fontsize=12)
    ax1.set_xlabel('Predicted Label', fontsize=12)
    
    # Plot normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', ax=ax2,
                xticklabels=CLASS_NAMES.values(),
                yticklabels=CLASS_NAMES.values())
    ax2.set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=12)
    ax2.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nConfusion matrix saved to: {save_path}")
    
    return cm, cm_normalized


def plot_calibration_curve(true_labels, predictions, max_probs, save_path="calibration_curve.png"):
    """Plot calibration curve"""
    correct_predictions = (true_labels == predictions).astype(float)
    
    # Create bins
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = np.logical_and(max_probs > bin_lower, max_probs <= bin_upper)
        
        if np.sum(in_bin) > 0:
            bin_accuracies.append(np.mean(correct_predictions[in_bin]))
            bin_confidences.append(np.mean(max_probs[in_bin]))
            bin_counts.append(np.sum(in_bin))
        else:
            bin_accuracies.append(0)
            bin_confidences.append((bin_lower + bin_upper) / 2)
            bin_counts.append(0)
    
    # Plot
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
    
    # Actual calibration
    ax.plot(bin_confidences, bin_accuracies, 'o-', label='Model Calibration', 
            markersize=8, linewidth=2)
    
    # Add bin counts as text
    for conf, acc, count in zip(bin_confidences, bin_accuracies, bin_counts):
        if count > 0:
            ax.text(conf, acc, f'n={count}', fontsize=8, ha='right')
    
    ax.set_xlabel('Confidence (Max Probability)', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Calibration Curve', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Calibration curve saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Alzheimer's MRI Classification Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    python evaluate.py ./test_images
    python evaluate.py ./test_images --temperature 1.5
    python evaluate.py ./test_images --output results

Expected folder structure:
    test_images/
        Mild Dementia/*.jpg
        Moderate Dementia/*.jpg
        Non Demented/*.jpg
        Very mild Dementia/*.jpg
        """
    )
    
    parser.add_argument(
        'folder',
        type=str,
        help='Path to folder containing class subdirectories with images'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=TEMPERATURE,
        help=f'Temperature scaling parameter (default: {TEMPERATURE} from config)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='evaluation_results',
        help='Output directory for results (default: evaluation_results)'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    print("="*60)
    print("ALZHEIMER'S MRI CLASSIFICATION - MODEL EVALUATION")
    print("="*60)
    print(f"Model: {MODEL_NAME}")
    print(f"Temperature: {args.temperature}")
    print(f"Output directory: {output_dir}")
    
    # Load model
    model, processor, device = load_model()
    
    # Load dataset
    try:
        image_paths, true_labels = load_dataset_from_folder(args.folder)
    except (FileNotFoundError, ValueError) as e:
        print(f"\nError: {e}")
        print("\nExpected folder structure:")
        for class_name in CLASS_NAMES.values():
            print(f"  {args.folder}/{class_name}/*.jpg")
        sys.exit(1)
    
    # Evaluate
    predictions, true_labels, all_probs, max_probs = evaluate_model(
        model, processor, device, image_paths, true_labels, args.temperature
    )
    
    # Print metrics
    accuracy, precision, recall, f1, support, ece = print_metrics(
        true_labels, predictions, max_probs
    )
    
    # Plot confusion matrix
    cm, cm_normalized = plot_confusion_matrix(
        true_labels, predictions,
        save_path=output_dir / "confusion_matrix.png"
    )
    
    # Plot calibration curve
    plot_calibration_curve(
        true_labels, predictions, max_probs,
        save_path=output_dir / "calibration_curve.png"
    )
    
    # Save detailed report
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write("ALZHEIMER'S MRI CLASSIFICATION - EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Temperature: {args.temperature}\n")
        f.write(f"Dataset: {args.folder}\n")
        f.write(f"Total images: {len(true_labels)}\n\n")
        
        f.write(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"Expected Calibration Error (ECE): {ece:.4f}\n\n")
        
        f.write("Per-Class Metrics:\n")
        f.write("-"*60 + "\n")
        f.write(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}\n")
        f.write("-"*60 + "\n")
        
        for i, class_name in CLASS_NAMES.items():
            f.write(f"{class_name:<20} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {support[i]:<10.0f}\n")
        
        f.write("\n" + classification_report(
            true_labels,
            predictions,
            target_names=[CLASS_NAMES[i] for i in sorted(CLASS_NAMES.keys())],
            labels=list(CLASS_NAMES.keys()),
            zero_division=0,
        ))
    
    print(f"\nDetailed report saved to: {report_path}")
    print("\n" + "="*60)
    print("Evaluation complete!")
    print("="*60)


if __name__ == "__main__":
    main()
