import json
import os
import io
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, ALL, html, no_update, dcc
import dash_bootstrap_components as dbc

from app.core.analysis.ml import (
    calculate_silhouette_scores, apply_kmeans_clustering, 
    get_pca_features, get_umap_features, apply_dbscan_clustering, 
    apply_hdbscan_clustering, create_density_map,
    load_classifier_model, classify_wafers
)
from app.core.simulation.engine import generate_wafers
from app.data.pipeline import wafers_to_json, wafers_from_json
from app.ui.app import app
from app.ui.figures import create_trend_figure, create_wafer_thumbnail_img, create_interactive_wafer_figure, create_silhouette_figure

@app.callback(
    Output('wafer-data-store', 'data'),
    Output('results-store', 'data'),
    Input('wafer-data-store', 'data') # This is now just a trigger for the initial load
)
def generate_initial_data(existing_data):
    """
    If the app is loading for the first time (existing_data is None),
    this callback generates the initial set of wafers and populates the stores.
    """
    if existing_data is not None:
        return no_update, no_update

    print("No data in store. Generating initial wafer data...")
    wafers_obj = generate_wafers(num_wafers=50)
    
    results_df = pd.DataFrame({'Wafer Name': [w.name for w in wafers_obj]})
    initial_results_json = results_df.to_json(orient='split')
    initial_wafers_json = wafers_to_json(wafers_obj)

    return initial_wafers_json, initial_results_json

@app.callback(
    Output('silhouette-plot', 'figure'),
    Output('k-slider', 'value'),
    Input('wafer-data-store', 'data')
)
def update_silhouette_plot(wafers_json):
    """
    After the initial data is loaded, this callback calculates the silhouette scores
    and updates the silhouette plot and the k-slider with the optimal k.
    """
    if wafers_json is None:
        return go.Figure(), 3 # Return empty figure and default k

    wafers_obj = wafers_from_json(wafers_json)
    features_raw = np.array([create_density_map(w).flatten() for w in wafers_obj])
        
    print("Calculating silhouette scores for initial data...")
    silhouette_scores = calculate_silhouette_scores(features_raw)
    if not silhouette_scores:
        return go.Figure(), 3
        
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    
    print(f"Optimal k found: {best_k}")
    silhouette_fig = create_silhouette_figure(silhouette_scores, best_k)
    
    return silhouette_fig, best_k

@app.callback(
    Output('kmeans-controls', 'style'),
    Input('algorithm-switcher', 'value')
)
def toggle_kmeans_controls(algorithm):
    return {'display': 'block'} if algorithm == 'kmeans' else {'display': 'none'}

@app.callback(
    Output('wafer-data-store', 'data', allow_duplicate=True),
    Output('results-store', 'data', allow_duplicate=True),
    Output('classification-store', 'data'),
    Input('run-analysis-button', 'n_clicks'),
    [
        State('algorithm-switcher', 'value'),
        State('dim-reduction-switcher', 'value'),
        State('k-slider', 'value'),
        State('classify-checklist', 'value'),
        State('results-store', 'data'),
        State('wafer-data-store', 'data')
    ],
    prevent_initial_call=True
)
def run_analysis(n_clicks, algorithm, dim_reduction, k_value, classify_wafers_flag, results_json, wafers_json):
    
    if wafers_json is None:
        return no_update, no_update, no_update
        
    wafers_obj = wafers_from_json(wafers_json)
    # Regenerate features from the current state of the wafers
    features_raw = np.array([create_density_map(w).flatten() for w in wafers_obj])

    # --- 1. Clustering Analysis ---
    run_name = f"{algorithm.upper()}_k={k_value}" if algorithm == 'kmeans' else algorithm.upper()
    run_name += f"_{dim_reduction.upper() if dim_reduction != 'none' else 'NoRed'}"

    if dim_reduction == 'pca':
        current_features = get_pca_features(features_raw)
    elif dim_reduction == 'umap':
        current_features = get_umap_features(features_raw)
    else:
        current_features = features_raw.copy()

    # Sanitize features to prevent issues with clustering algorithms
    current_features = np.nan_to_num(current_features)

    if algorithm == 'kmeans':
        apply_kmeans_clustering(wafers_obj, current_features, k_value)
    elif algorithm == 'dbscan':
        apply_dbscan_clustering(wafers_obj, current_features)
    elif algorithm == 'hdbscan':
        apply_hdbscan_clustering(wafers_obj, current_features)
    
    results_df = pd.read_json(io.StringIO(results_json), orient='split')
    new_labels = [w.cluster_label for w in wafers_obj]
    results_df[run_name] = new_labels
    
    # --- 2. Classification Analysis ---
    classification_results = {}
    if 'run' in classify_wafers_flag:
        print("Running classification...")
        import tensorflow as tf
        from app.config import MODEL_PATH, CLASSES_PATH, FORCE_CPU

        if FORCE_CPU:
            tf.config.set_visible_devices([], 'GPU')
            print("Forcing CPU for classification.")

        # Lazy load the model
        classifier_model = load_classifier_model(MODEL_PATH)
        classifier_classes = np.load(CLASSES_PATH, allow_pickle=True) if os.path.exists(CLASSES_PATH) else []
        
        classify_wafers(wafers_obj, classifier_model, classifier_classes)
        classification_results = {
            'Wafer Name': [w.name for w in wafers_obj],
            'Classification': [w.classification_label for w in wafers_obj],
            'Confidence': [f"{w.classification_confidence:.2f}" for w in wafers_obj]
        }
        
    # --- 3. Update Stores ---
    updated_wafers_json = wafers_to_json(wafers_obj)
    updated_results_json = results_df.to_json(orient='split')
    
    return updated_wafers_json, updated_results_json, classification_results

@app.callback(
    Output('results-table-div', 'children'),
    Input('results-store', 'data')
)
def update_results_table(results_json):
    if not results_json:
        return "Run an analysis to see comparison results."
    results_df = pd.read_json(io.StringIO(results_json), orient='split')

    if len(results_df.columns) == 1:
        return "Run an analysis to see comparison results."
    return dbc.Table.from_dataframe(results_df, striped=True, bordered=True, hover=True, responsive=True)

@app.callback(
    Output('comparison-gallery', 'children'),
    Input('results-store', 'data'),
    State('wafer-data-store', 'data'),
    State('size-slider', 'value')
)
def update_comparison_view(results_json, wafers_json, size):
    if not results_json or not wafers_json:
        return html.P("Run an analysis to see comparison results.")

    results_df = pd.read_json(io.StringIO(results_json), orient='split')
    wafers_data = json.loads(wafers_json)
    wafers_df = pd.DataFrame(wafers_data)

    if len(results_df.columns) == 1:
        return html.P("Run an analysis to see comparison results.")

    wafers_df_no_cluster = wafers_df.drop(columns=['cluster_label'])
    comparison_runs = results_df.columns[1:] # Exclude 'Wafer Name'
    
    accordion_items = []
    for run in comparison_runs:
        run_results = results_df[['Wafer Name', run]].rename(columns={run: 'cluster_label'})
        merged_df = pd.merge(wafers_df_no_cluster, run_results, left_on='name', right_on='Wafer Name')
        
        clusters = sorted(merged_df['cluster_label'].unique())
        
        cluster_galleries = []
        for cluster in clusters:
            cluster_wafers = merged_df[merged_df['cluster_label'] == cluster]
            cluster_title = f"Cluster {cluster}" if cluster != -1 else "Unclustered"
            
            thumbnails = [html.Img(src=create_wafer_thumbnail_img(w), style={'width': f'{size}px', 'height': f'{size}px', 'margin': '5px'}, id={'type': 'wafer-img', 'name': w['name']}) for w in cluster_wafers.to_dict('records')]
            
            cluster_galleries.append(dbc.Card([
                dbc.CardHeader(f"{cluster_title} ({len(thumbnails)} wafers)"),
                dbc.CardBody(html.Div(thumbnails, style={'display': 'flex', 'flex-wrap': 'wrap'}))
            ], className="mt-2"))

        accordion_items.append(dbc.AccordionItem(
            title=run,
            children=cluster_galleries,
            item_id=run
        ))

    return dbc.Accordion(accordion_items, always_open=True, active_item=[run for run in comparison_runs])

@app.callback(
    Output('classification-gallery', 'children'),
    Input('classification-store', 'data'),
    State('wafer-data-store', 'data'),
    State('size-slider', 'value')
)
def update_classification_gallery(classification_json, wafers_json, size):
    if not classification_json or not wafers_json or 'Classification' not in classification_json:
        return html.P("Run classification to see results.")

    classification_df = pd.DataFrame(classification_json)
    wafers_data = json.loads(wafers_json)
    wafers_df = pd.DataFrame(wafers_data)
    
    # Join with classification results
    merged_df = pd.merge(wafers_df, classification_df, left_on='name', right_on='Wafer Name')

    classes = sorted(merged_df['Classification'].unique())
    
    accordion_items = []
    for cls in classes:
        class_wafers = merged_df[merged_df['Classification'] == cls]
        
        thumbnails = [html.Img(src=create_wafer_thumbnail_img(w), style={'width': f'{size}px', 'height': f'{size}px', 'margin': '5px'}, id={'type': 'wafer-img', 'name': w['name']}) for w in class_wafers.to_dict('records')]
        
        accordion_items.append(dbc.AccordionItem(
            title=f"{cls} ({len(thumbnails)} wafers)",
            children=html.Div(thumbnails, style={'display': 'flex', 'flex-wrap': 'wrap'})
        ))

    return dbc.Accordion(accordion_items, always_open=True, active_item=[cls for cls in classes])

@app.callback(
    Output('trend-plot', 'figure'),
    Input('wafer-data-store', 'data')
)
def update_trend_plot(wafers_json):
    if not wafers_json:
        return go.Figure()
    wafers_data = json.loads(wafers_json)
    return create_trend_figure(wafers_data)

@app.callback(
    Output('thumbnail-gallery', 'children'),
    Input('trend-plot', 'selectedData'),
    Input('size-slider', 'value'),
    State('wafer-data-store', 'data')
)
def update_thumbnails(selected_data, size, wafers_json):
    if selected_data is None or not selected_data['points'] or not wafers_json:
        return html.P("Select points on the trend plot to see wafer thumbnails.")
    
    wafers_data = json.loads(wafers_json)
    selected_names = [point['customdata'][0] for point in selected_data['points']]
    selected_wafers = [w for w in wafers_data if w['name'] in selected_names]
    
    if not selected_wafers:
        return html.P("No wafers found for selection.")
    
    return [html.Img(src=create_wafer_thumbnail_img(w), style={'width': f'{size}px', 'height': f'{size}px', 'margin': '5px'}, id={'type': 'wafer-img', 'name': w['name']}) for w in selected_wafers]

@app.callback(
    Output('all-wafers-gallery', 'children'),
    Input('size-slider', 'value'),
    Input('wafer-data-store', 'data')
)
def update_all_wafers_gallery(size, wafers_json):
    if not wafers_json:
        return html.P("No data available.")
    wafers_data = json.loads(wafers_json)
    return [html.Img(src=create_wafer_thumbnail_img(w), style={'width': f'{size}px', 'height': f'{size}px', 'margin': '5px'}, id={'type': 'wafer-img', 'name': w['name']}) for w in wafers_data]

@app.callback(
    Output("wafer-modal", "is_open"),
    Output("modal-header", "children"),
    Output("modal-body-content", "children"),
    Input({'type': 'wafer-img', 'name': ALL}, 'n_clicks'),
    State('wafer-data-store', 'data'),
    prevent_initial_call=True
)
def open_wafer_modal(n_clicks, wafers_json):
    if not any(n_clicks):
        return no_update, no_update, no_update

    clicked_id = ctx.triggered_id
    wafer_name = clicked_id['name']
    
    wafers_data = json.loads(wafers_json)
    wafer_dict = next((w for w in wafers_data if w['name'] == wafer_name), None)
    
    if wafer_dict is None:
        return False, None, None

    modal_header = f"Interactive Wafer Map: {wafer_name}"
    modal_body = dcc.Graph(figure=create_interactive_wafer_figure(wafer_dict), responsive=True)
    
    return True, modal_header, modal_body

