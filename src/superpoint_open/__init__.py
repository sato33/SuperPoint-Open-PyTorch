"""Independent public SuperPoint model and package foundation."""

from .model import MagicPoint, SuperPoint
from .weights import load_weights, save_weights

__version__ = "0.1.0"

__all__ = ["MagicPoint", "SuperPoint", "load_weights", "save_weights", "__version__"]
