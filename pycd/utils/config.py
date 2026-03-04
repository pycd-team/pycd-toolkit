# pycd/utils/config.py

import yaml
import json

def load_config(path: str):
    """
    Load a YAML or JSON configuration file and return a dict.
    Supports .yaml/.yml/.json extensions.
    """
    if path.endswith(('.yaml', '.yml')):
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    elif path.endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {path}")

