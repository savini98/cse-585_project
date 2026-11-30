import os

import torch
import yaml

# Follow simulation_metadata.device in the config (main.py sets ABM_CONFIG before importing this),
# so `device: cpu` keeps every tensor on the CPU even on a GPU node.
_config = os.environ.get("ABM_CONFIG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
_device = yaml.safe_load(open(_config))["simulation_metadata"].get("device", "cuda")
USE_GPU = _device.startswith("cuda") and torch.cuda.is_available()
DEVICE = 'cuda' if USE_GPU else 'cpu'
