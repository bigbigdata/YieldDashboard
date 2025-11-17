import json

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