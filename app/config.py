import os

# --- Project Root ---
# To make the config independent of the execution path, we define the project root.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# --- Execution Configuration ---
# Set to True to disable GPU and force CPU execution for stability.
FORCE_CPU = True

# --- Model Configuration ---
GRID_SIZE = 64  # Must match the input size of the CNN

# --- Model and Data Paths ---
# We define these relative to the project root to ensure they work from any script.
MODEL_DIR = os.path.join(PROJECT_ROOT, "app", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "wafer_classifier.h5")
CLASSES_PATH = os.path.join(MODEL_DIR, "classifier_classes.npy")


# --- Training Configuration ---
# These parameters are used by scripts/train_classifier.py
NUM_SAMPLES_PER_CLASS = 200  # Number of wafers to generate for each defect type
EPOCHS = 20
BATCH_SIZE = 32
