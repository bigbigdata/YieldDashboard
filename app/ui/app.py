import dash
import dash_bootstrap_components as dbc

# This file is separated from the layout and callbacks to prevent circular dependencies.
# The app object is instantiated here and imported by other modules.

app = dash.Dash(__name__, suppress_callback_exceptions=True, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Wafer Defect Analysis"

# The server attribute is necessary for WSGI server deployment (e.g., Gunicorn).
server = app.server
