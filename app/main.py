# app/main.py
from app.ui.app import app, server
from app.ui.layout import layout
from app.ui import callbacks

# By importing callbacks, we ensure they are registered with the app
app.layout = layout

if __name__ == '__main__':
    # The app is run with debugging enabled.
    # In a production environment, a WSGI server like Gunicorn would be used.
    # Example: gunicorn app.main:server -w 4
    app.run(debug=True, port=8051)