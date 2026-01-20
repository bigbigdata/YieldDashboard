import json
from datetime import datetime
from app.core.simulation.engine import Wafer, Die, WaferMap


def wafers_to_json(wafers_list):
    """Converts a list of Wafer objects to a JSON-serializable list of dicts."""
    return json.dumps([
        {
            'name': w.name,
            'timestamp': w.timestamp.isoformat(),
            'defect_count': int(w.defect_count),
            'cluster_label': int(w.cluster_label),
            'classification_label': w.classification_label,
            'classification_confidence': float(w.classification_confidence),
            'diameter_mm': w.wafermap.diameter_mm,
            'dies': [{'x': d.x, 'y': d.y, 'defect': bool(d.defect)} for d in w.wafermap.dies]
        }
        for w in wafers_list
    ])

def wafers_from_json(json_string):
    """Converts a JSON string back into a list of Wafer objects."""
    wafers_data = json.loads(json_string)
    wafers_list = []
    for w_data in wafers_data:
        # Recreate the Wafer object
        wafer = Wafer(name=w_data['name'])
        
        # Re-assign attributes from the serialized data
        wafer.timestamp = datetime.fromisoformat(w_data['timestamp'])
        wafer.defect_count = w_data['defect_count']
        wafer.cluster_label = w_data['cluster_label']
        wafer.classification_label = w_data['classification_label']
        wafer.classification_confidence = w_data['classification_confidence']
        
        # Recreate the WaferMap and its dies
        wafer.wafermap = WaferMap(diameter_mm=w_data['diameter_mm'])
        wafer.wafermap.dies = [Die(d['x'], d['y'], d['defect']) for d in w_data['dies']]
        
        wafers_list.append(wafer)
        
    return wafers_list