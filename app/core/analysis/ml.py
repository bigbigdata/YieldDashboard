import numpy as np
import os
import tensorflow as tf
import hdbscan
import umap
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from joblib import Parallel, delayed
from kneed import KneeLocator

from app.config import GRID_SIZE


def get_wafer_features(wafers):
    """
    Extracts the flattened binary defect map from each wafer to use as features.
    """
    return np.array([w.wafermap.get_defect_map_as_binary_array() for w in wafers])

def get_pca_features(features, n_components=0.95):
    """
    Applies PCA to reduce the dimensionality of the feature set.
    If n_components is a float, it's treated as the desired variance ratio.
    """
    pca = PCA(n_components=n_components, random_state=42)
    transformed_features = pca.fit_transform(features)
    print(f"PCA selected {pca.n_components_} components to explain {n_components*100:.0f}% of variance.")
    return transformed_features

def get_umap_features(features, n_components=10, random_state=42):
    """
    Applies UMAP to reduce the dimensionality of the feature set.
    """
    reducer = umap.UMAP(
        n_components=n_components,
        random_state=random_state,
        n_neighbors=15,  # Default, but can be tuned
        min_dist=0.1     # Default, but can be tuned
    )
    transformed_features = reducer.fit_transform(features)
    print(f"UMAP transformed features to {n_components} dimensions.")
    return transformed_features

def _calculate_score_for_k(k, features):
    """Helper function to calculate silhouette score for a single k."""
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    score = silhouette_score(features, labels)
    return k, score

def calculate_silhouette_scores(features, k_range=range(2, 16)):
    """
    Calculates the silhouette score for a range of k values for KMeans clustering in parallel.
    """
    results = Parallel(n_jobs=-1)(
        delayed(_calculate_score_for_k)(k, features) for k in k_range
    )
    return dict(results)

def apply_kmeans_clustering(wafers, features, n_clusters):
    """
    Applies KMeans clustering and assigns the cluster label to each wafer.
    """
    if not n_clusters or n_clusters < 2:
        for wafer in wafers:
            wafer.cluster_label = -1
        return

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    for wafer, label in zip(wafers, labels):
        wafer.cluster_label = int(label)

def find_optimal_eps(features, min_samples=3):
    """
    Calculates the optimal epsilon for DBSCAN using the k-distance graph.
    """
    # Calculate the distance to the k-th nearest neighbor (k=min_samples)
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors_fit = neighbors.fit(features)
    distances, indices = neighbors_fit.kneighbors(features)

    # Sort the distances and find the elbow
    distances = np.sort(distances[:, min_samples-1], axis=0)
    i = np.arange(len(distances))
    
    # Use kneed to find the elbow of the curve
    kneedle = KneeLocator(i, distances, S=1.0, curve='convex', direction='increasing')
    
    if kneedle.elbow_y:
        print(f"Found optimal eps: {kneedle.elbow_y:.4f}")
        return kneedle.elbow_y
    else:
        # Fallback if no elbow is found
        print("Could not find elbow, using fallback eps.")
        return 0.5 # A default small value

def apply_dbscan_clustering(wafers, features):
    """
    Applies DBSCAN clustering with an adaptively chosen epsilon (eps).
    """
    min_samples = 3
    eps = find_optimal_eps(features, min_samples=min_samples)
    
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(features)
    for wafer, label in zip(wafers, labels):
        wafer.cluster_label = int(label)

def apply_hdbscan_clustering(wafers, features):
    """
    Applies HDBSCAN clustering, which is robust to varying cluster densities.
    """
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2, gen_min_span_tree=True)
    labels = clusterer.fit_predict(features)
    for wafer, label in zip(wafers, labels):
        wafer.cluster_label = int(label)

def create_density_map(wafer, grid_size=GRID_SIZE, sigma=1.5):
    """
    Converts wafer defect data into a 2D density map.

    Args:
        wafer (Wafer): The Wafer object containing defect data.
        grid_size (int): The size of the output grid (e.g., 64 for a 64x64 image).
        sigma (float): The standard deviation for the Gaussian kernel.

    Returns:
        np.ndarray: A 2D NumPy array representing the density map.
    """
    wafer_map = np.zeros((grid_size, grid_size))
    radius = wafer.wafermap.diameter_mm / 2.0

    # Create a binary map of defects on the grid
    for die in wafer.wafermap.dies:
        if die.defect:
            # Normalize coordinates from (-radius, +radius) to (0, grid_size-1)
            x = int((die.x + radius) / (2 * radius) * (grid_size - 1))
            y = int((die.y + radius) / (2 * radius) * (grid_size - 1))
            
            # Ensure coordinates are within bounds
            if 0 <= x < grid_size and 0 <= y < grid_size:
                wafer_map[y, x] = 1  # Use [y, x] for image-like indexing

    # Apply Gaussian filter to create a smooth density map
    density_map = gaussian_filter(wafer_map, sigma=sigma)
    
    return density_map

# --- CNN Classification ---

def preprocess_wafers_for_cnn(wafers, grid_size=GRID_SIZE):
    """
    Takes a list of Wafer objects and prepares them for CNN classification.
    
    This involves creating density maps, reshaping for the CNN input, and normalizing.
    
    Args:
        wafers (list): A list of Wafer objects.
        grid_size (int): The grid size for the density maps.

    Returns:
        np.ndarray: A preprocessed batch of wafer data ready for the CNN.
    """
    # Create density maps
    density_maps = np.array([create_density_map(w, grid_size=grid_size) for w in wafers])
    
    # Reshape for CNN input: (samples, height, width, channels)
    X = density_maps.reshape((-1, grid_size, grid_size, 1))
    
    # Normalize pixel values from [0, max] to [0, 1]
    X = X / np.max(X) if np.max(X) > 0 else X
    
    return X

def load_classifier_model(model_path):
    """
    Loads the trained Keras model.
    Returns None if the model file doesn't exist.
    """
    import os
    import tensorflow as tf
    if not os.path.exists(model_path):
        print(f"Model file not found at: {model_path}")
        return None
    print("Loading classifier model...")
    model = tf.keras.models.load_model(model_path)
    if model:
        try:
            # Build the model by calling it on a dummy input to ensure it's fully initialized.
            dummy_input = tf.zeros((1, 64, 64, 1))
            _ = model(dummy_input)
            print("Classifier model built successfully upon loading.")
        except Exception as e:
            print(f"Error building classifier model on load: {e}")
    return model

def classify_wafers(wafers, model, class_names, grid_size=GRID_SIZE):
    """
    Classifies a list of wafers using the provided CNN model.
    Assigns `classification_label` and `classification_confidence` to each wafer.
    """
    if model is None:
        print("Model not loaded, skipping classification.")
        for w in wafers:
            w.classification_label = "N/A"
            w.classification_confidence = 0.0
        return

    print(f"Classifying {len(wafers)} wafers...")
    
    # Preprocess the wafer data for the CNN
    X = preprocess_wafers_for_cnn(wafers, grid_size=grid_size)

    # Get predictions
    predictions = model.predict(X)
    
    # Assign labels and confidence scores
    predicted_class_indices = np.argmax(predictions, axis=1)
    
    for i, wafer in enumerate(wafers):
        class_index = predicted_class_indices[i]
        wafer.classification_label = class_names[class_index]
        wafer.classification_confidence = float(predictions[i][class_index])