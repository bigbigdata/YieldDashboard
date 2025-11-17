import dash
from dash import dcc, html, Input, Output, State, dash_table, ctx, ALL
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import json
import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import tensorflow as tf

# Disable GPU for TensorFlow
try:
    # Hide all GPUs from TensorFlow. This must be done at the very beginning.
    tf.config.set_visible_devices([], 'GPU')
    print("GPU support for TensorFlow has been explicitly disabled.")
except (AttributeError, RuntimeError) as e:
    print(f"Could not disable GPU for TensorFlow: {e}")

# Import our custom modules
from app.core.simulation.engine import generate_wafers, Wafer
from app.core.analysis.ml import (
    calculate_silhouette_scores, apply_kmeans_clustering, 
    get_pca_features, get_umap_features, apply_dbscan_clustering, 
    apply_hdbscan_clustering, create_density_map,
    load_classifier_model, classify_wafers
)
from app.data.pipeline import wafers_to_json

# --- 1. Global Configuration and Model Loading ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_PATH = os.path.join(MODEL_DIR, "wafer_classifier.h5")
CLASSES_PATH = os.path.join(MODEL_DIR, "classifier_classes.npy")

CLASSIFIER_MODEL = load_classifier_model(MODEL_PATH)
CLASSIFIER_CLASSES = np.load(CLASSES_PATH, allow_pickle=True) if os.path.exists(CLASSES_PATH) else []

# --- 2. Data Generation and Initial Analysis ---
print("Generating initial wafer data...")
wafers_obj = generate_wafers(num_wafers=50)
print("Creating density map features...")
density_maps = [create_density_map(w) for w in wafers_obj]
features_raw = np.array([dm.flatten() for dm in density_maps])


# Create initial DataFrame for the results table
results_df = pd.DataFrame({'Wafer Name': [w.name for w in wafers_obj]})
initial_results_json = results_df.to_json(orient='split')

print("Calculating silhouette scores...")
silhouette_scores = calculate_silhouette_scores(features_raw)
best_k = max(silhouette_scores, key=silhouette_scores.get)
# Set the initial wafers json without clustering
initial_wafers_json = wafers_to_json(wafers_obj)

# --- 3. Figure Creation Functions ---
def create_trend_figure(wafers_data):
    """Creates trend figure from wafer data (list of dicts)."""
    df = pd.DataFrame(wafers_data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Check if clustering has been run
    if 'cluster_label' in df.columns and df['cluster_label'].nunique() > 1:
        df['cluster'] = [f"Cluster {w['cluster_label']}" if w['cluster_label'] != -1 else "Unclustered" for w in wafers_data]
        color_by = 'cluster'
    else:
        color_by = None

    df = df.sort_values('timestamp')
    fig = px.scatter(
        df,
        x='timestamp',
        y='defect_count',
        color=color_by,
        title='Defect Count (DPC) Time Trend',
        hover_data=['name']
    )
    fig.update_traces(mode='lines+markers')
    fig.update_layout(xaxis_title="Timestamp", yaxis_title="Defect Count", clickmode='event+select')
    return fig

def create_wafer_thumbnail_img(wafer_dict):
    """Creates a static wafer thumbnail image from a wafer dictionary."""
    dies = wafer_dict['dies']
    defective_dies = [d for d in dies if d['defect']]
    good_dies = [d for d in dies if not d['defect']]
    
    fig, ax = plt.subplots(figsize=(2, 2), dpi=80)
    ax.scatter([d['x'] for d in good_dies], [d['y'] for d in good_dies], c='#bdc3c7', marker='s', s=10)
    ax.scatter([d['x'] for d in defective_dies], [d['y'] for d in defective_dies], c='#e74c3c', marker='s', s=10)
    
    wafer_radius = wafer_dict['diameter_mm'] / 2
    circle = plt.Circle((0, 0), wafer_radius, color='black', fill=False)
    ax.add_artist(circle)
    
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-wafer_radius - 10, wafer_radius + 10)
    ax.set_ylim(-wafer_radius - 10, wafer_radius + 10)
    ax.axis('off')
    
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    data = base64.b64encode(buf.getbuffer()).decode("utf8")
    return f"data:image/png;base64,{data}"

def create_interactive_wafer_figure(wafer_dict):
    """Creates an interactive Plotly figure for a single wafer."""
    fig = go.Figure(go.Scattergl(
        x=[d['x'] for d in wafer_dict['dies']],
        y=[d['y'] for d in wafer_dict['dies']],
        mode='markers',
        marker=dict(
            color=['#e74c3c' if d['defect'] else '#bdc3c7' for d in wafer_dict['dies']],
            size=12 * 0.7, # die_size_mm is constant
            symbol='square'
        )
    ))
    cluster_text = f"Cluster {wafer_dict['cluster_label']}" if wafer_dict['cluster_label'] != -1 else "Unclustered"
    fig.update_layout(
        title=f"{wafer_dict['name']} ({cluster_text})",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        margin=dict(l=40, r=40, b=40, t=40), plot_bgcolor='white',
        height=600
    )
    wafer_radius = wafer_dict['diameter_mm'] / 2
    fig.add_shape(type="circle", xref="x", yref="y", x0=-wafer_radius, y0=-wafer_radius, x1=wafer_radius, y1=wafer_radius, line_color="black")
    return fig

silhouette_fig = go.Figure(go.Scatter(x=list(silhouette_scores.keys()), y=list(silhouette_scores.values()), mode='lines+markers'))
silhouette_fig.add_vline(x=best_k, line_width=2, line_dash="dash", line_color="red", annotation_text=f"Best k={best_k}", annotation_position="top left")
silhouette_fig.update_layout(title='Silhouette Score for Optimal k', xaxis_title='Number of Clusters (k)', yaxis_title='Silhouette Score')

# --- 4. App Initialization ---
app = dash.Dash(__name__, suppress_callback_exceptions=True, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Wafer Defect Analysis"

# --- 5. App Layout ---
controls = dbc.Card([
    dbc.CardBody([
        html.H5("Analysis Controls"),
        dbc.Label("Clustering Algorithm"),
        dbc.RadioItems(
            options=[
                {"label": "KMeans", "value": "kmeans"},
                {"label": "DBSCAN", "value": "dbscan"},
                {"label": "HDBSCAN", "value": "hdbscan"},
            ],
            value="kmeans",
            id="algorithm-switcher",
        ),
        html.Hr(),
        dbc.Label("Dimensionality Reduction"),
        dbc.RadioItems(
            options=[
                {"label": "None", "value": "none"},
                {"label": "PCA", "value": "pca"},
                {"label": "UMAP", "value": "umap"},
            ],
            value="none",
            id="dim-reduction-switcher",
        ),
        html.Hr(),
        html.Div(id='kmeans-controls', children=[
            dcc.Graph(id='silhouette-plot', figure=silhouette_fig),
            html.P("Select number of clusters (k):"),
            dcc.Slider(id='k-slider', min=2, max=15, step=1, value=best_k, marks={i: str(i) for i in range(2, 16)}),
        ]),
        html.Hr(),
        dbc.Label("Pattern Classification (CNN)"),
        dbc.Checklist(
            options=[{"label": "Run Classification", "value": "run"}],
            value=[],
            id="classify-checklist",
        ),
        dbc.Button("Run Analysis", id="run-analysis-button", n_clicks=0, className="w-100 mt-3"),
    ])
], className="mb-4")

app.layout = dbc.Container(fluid=True, children=[
    dcc.Store(id='wafer-data-store', data=initial_wafers_json),
    dcc.Store(id='results-store', data=initial_results_json),
    dcc.Store(id='classification-store', data={}),
    dbc.Modal(id="wafer-modal", size="xl", is_open=False, children=[
        dbc.ModalHeader(id="modal-header"),
        dbc.ModalBody(id="modal-body-content"),
    ]),
    html.H1("Wafer Defect Simulation & Analysis Dashboard", className="my-4"),
    dbc.Row([
        dbc.Col(md=4, children=controls),
        dbc.Col(md=8, children=dbc.Card(dcc.Graph(id='trend-plot')))
    ]),
    dbc.Row(className="mt-4", children=[
        dbc.Col(children=[
            dbc.Card([
                dbc.CardHeader(html.Div([
                    "Wafer Thumbnails",
                    html.Div([
                        html.Label("Thumbnail Size:", style={'margin-right': '10px'}),
                        dcc.Slider(id='size-slider', min=100, max=250, step=10, value=150, marks={i: str(i) for i in range(100, 251, 50)}, className='flex-grow-1'),
                    ], style={'display': 'flex', 'align-items': 'center', 'width': '300px', 'float': 'right'})
                ])), 
                dbc.CardBody(dbc.Tabs([
                    dbc.Tab(label="Selected", children=html.Div(id='thumbnail-gallery', style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}, children=html.P("Select points on the trend plot to see wafer thumbnails."))),
                    dbc.Tab(label="All Wafers", children=html.Div(id='all-wafers-gallery', style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'})),
                ]))
            ])
        ]),
    ]),
    dbc.Row(className="mt-4", children=[
        dbc.Col(dbc.Card([
            dbc.CardHeader("Analysis Results"),
            dbc.CardBody(dbc.Tabs([
                dbc.Tab(label="Clustering Comparison", children=html.Div(id='comparison-gallery')),
                dbc.Tab(label="Classification Results", children=html.Div(id='classification-gallery', children="Run classification to see results.")),
                dbc.Tab(label="Summary Table", children=html.Div(id='results-table-div', children="Run an analysis to see comparison results.")),
            ]))
        ]))
    ]),
])

# --- 6. Callbacks for Interactivity ---
@app.callback(
    Output('kmeans-controls', 'style'),
    Input('algorithm-switcher', 'value')
)
def toggle_kmeans_controls(algorithm):
    return {'display': 'block'} if algorithm == 'kmeans' else {'display': 'none'}

@app.callback(
    Output('wafer-data-store', 'data'),
    Output('results-store', 'data'),
    Output('classification-store', 'data'),
    Input('run-analysis-button', 'n_clicks'),
    State('algorithm-switcher', 'value'),
    State('dim-reduction-switcher', 'value'),
    State('k-slider', 'value'),
    State('classify-checklist', 'value'),
    State('results-store', 'data'),
    prevent_initial_call=True
)
def run_analysis(n_clicks, algorithm, dim_reduction, k_value, classify_wafers_flag, results_json):
    # --- 1. Clustering Analysis ---
    run_name = f"{algorithm.upper()}_k={k_value}" if algorithm == 'kmeans' else algorithm.upper()
    run_name += f"_{dim_reduction.upper() if dim_reduction != 'none' else 'NoRed'}"

    if dim_reduction == 'pca':
        current_features = get_pca_features(features_raw)
    elif dim_reduction == 'umap':
        current_features = get_umap_features(features_raw)
    else:
        current_features = features_raw.copy()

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
        classify_wafers(wafers_obj, CLASSIFIER_MODEL, CLASSIFIER_CLASSES)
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
        return False, None, None

    clicked_id = ctx.triggered_id
    wafer_name = clicked_id['name']
    
    wafers_data = json.loads(wafers_json)
    wafer_dict = next((w for w in wafers_data if w['name'] == wafer_name), None)
    
    if wafer_dict is None:
        return False, None, None

    modal_header = f"Interactive Wafer Map: {wafer_name}"
    modal_body = dcc.Graph(figure=create_interactive_wafer_figure(wafer_dict), responsive=True)
    
    return True, modal_header, modal_body