from dash import dcc, html
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import numpy as np
import pandas as pd

from app.core.analysis.ml import calculate_silhouette_scores, create_density_map
from app.core.simulation.engine import generate_wafers
from app.data.pipeline import wafers_to_json
from app.ui.figures import create_silhouette_figure

# --- Components ---
# The initial figures are empty, they will be populated by callbacks.
silhouette_fig = go.Figure()
best_k = 3 # A default value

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

layout = dbc.Container(fluid=True, children=[
    dcc.Store(id='wafer-data-store', data=None),
    dcc.Store(id='results-store', data=None),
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
