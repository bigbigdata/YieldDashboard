import base64
import io

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Use the 'Agg' backend for Matplotlib to prevent it from trying to open a GUI window.
matplotlib.use('Agg')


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

def create_silhouette_figure(silhouette_scores, best_k):
    """Creates a figure for the silhouette scores."""
    fig = go.Figure(go.Scatter(x=list(silhouette_scores.keys()), y=list(silhouette_scores.values()), mode='lines+markers'))
    fig.add_vline(x=best_k, line_width=2, line_dash="dash", line_color="red", annotation_text=f"Best k={best_k}", annotation_position="top left")
    fig.update_layout(title='Silhouette Score for Optimal k', xaxis_title='Number of Clusters (k)', yaxis_title='Silhouette Score')
    return fig
