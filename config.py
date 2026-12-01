"""Configuration constants for Alzheimer's MRI Detector"""

# Model configuration
MODEL_ID = "fawadkhan/ViT_FineTuned_on_ImagesOASIS"

# Class labels (order must remain constant)
LABELS = ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"]

# Temperature scaling default
DEFAULT_TEMPERATURE = 1.0
