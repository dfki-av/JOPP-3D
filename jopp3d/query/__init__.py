"""Open-vocabulary querying of embedded 3D proposals."""
from .semantic import Query, TextEncoder, read_queries, segment_scene

__all__ = ["Query", "TextEncoder", "read_queries", "segment_scene"]
