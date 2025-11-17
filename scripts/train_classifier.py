
import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import shutil

# --- Force CPU execution for stability ---
tf.config.set_visible_devices([], 'GPU')

# --- Path Setup ---
# Add the project root to the Python path to allow importing from 'app'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.core.simulation.engine import Wafer, DefectGenerator
from app.core.analysis.ml import create_density_map

# --- Configuration ---
NUM_SAMPLES_PER_CLASS = 200  # Number of wafers to generate for each defect type
GRID_SIZE = 64  # Must match the input size of the CNN
EPOCHS = 20
BATCH_SIZE = 32
MODEL_DIR = os.path.join(project_root, "app", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "wafer_classifier.h5")

def generate_labeled_data():
    """
    Generates a balanced, labeled dataset of wafers, with one specific
    defect pattern per wafer.
    """
    print("Generating labeled wafer data...")
    wafers = []
    labels = []
    defect_gen = DefectGenerator()
    
    # Exclude 'random' as it's not a distinct class
    pattern_names = [p for p in defect_gen.patterns.keys() if p != 'random']

    for pattern_name in pattern_names:
        print(f"  Generating class: {pattern_name}")
        for i in range(NUM_SAMPLES_PER_CLASS):
            wafer = Wafer(name=f"{pattern_name}_{i:04d}")
            # Apply only one pattern, not additive
            defect_gen.apply_pattern(wafer.wafermap, pattern_name, additive=False)
            wafer.count_defects()
            
            # Only include wafers that have defects
            if wafer.defect_count > 0:
                wafers.append(wafer)
                labels.append(pattern_name)

    print(f"Generated a total of {len(wafers)} wafers.")
    return wafers, labels, pattern_names

def create_cnn_model(input_shape, num_classes):
    """
    Creates a lightweight CNN model suitable for 64x64 density maps.
    """
    print("Building CNN model...")
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        
        # First convolutional block
        tf.keras.layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        # Second convolutional block
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Third convolutional block
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        
        # Flatten and Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax') # Output layer
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model

def main():
    """Main training pipeline."""
    
    # --- 1. Verify GPU ---
    print("--- Verifying TensorFlow and GPU Setup ---")
    print(f"TensorFlow Version: {tf.__version__}")
    gpu_devices = tf.config.list_physical_devices('GPU')
    if gpu_devices:
        print(f"Found GPU: {gpu_devices[0]}")
        tf.config.experimental.set_memory_growth(gpu_devices[0], True)
    else:
        print("No GPU found. Training will proceed on CPU.")
    print("-" * 40)

    # --- 2. Generate Data ---
    wafers, labels, class_names = generate_labeled_data()
    
    # --- 3. Preprocess Data ---
    print("Preprocessing data (creating density maps)...")
    # Create density maps
    density_maps = np.array([create_density_map(w, grid_size=GRID_SIZE) for w in wafers])
    
    # Reshape for CNN input: (samples, height, width, channels)
    X = density_maps.reshape((-1, GRID_SIZE, GRID_SIZE, 1))
    
    # Normalize pixel values from [0, max] to [0, 1]
    X = X / np.max(X)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_integer = label_encoder.fit_transform(labels)
    y_categorical = tf.keras.utils.to_categorical(y_integer)
    
    num_classes = len(class_names)
    
    # Save the label encoder classes for later use in the dashboard
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    np.save(os.path.join(MODEL_DIR, 'classifier_classes.npy'), label_encoder.classes_)

    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y_categorical.shape}")
    print(f"Found {num_classes} classes: {', '.join(class_names)}")

    # --- 4. Split Data ---
    print("Splitting data into training and validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
    )

    # --- 5. Build, Train, and Save Model ---
    model = create_cnn_model(input_shape=(GRID_SIZE, GRID_SIZE, 1), num_classes=num_classes)
    
    print("Starting model training...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val)
    )
    
    print("Training complete.")
    
    # Save the final model
    print(f"Saving trained model to: {MODEL_PATH}")
    model.save(MODEL_PATH)
    
    print("-" * 40)
    print("✅ Model training and saving complete!")
    print("You can now integrate the saved model into the main dashboard application.")
    print("-" * 40)

if __name__ == "__main__":
    main()
