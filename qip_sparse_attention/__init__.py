"""Direct Key index sampling for sparse attention on classical hardware."""
from .cache import attend, compact
from .evidence import evidence_scores
from .qwen import QWEN_LAYOUT, QWEN_SMALL, QWEN_THRESHOLDS, group_queries
from .selector import KVLayout, address_probabilities, choose, prepare, select

__all__ = [
    "KVLayout", "QWEN_LAYOUT", "QWEN_SMALL", "QWEN_THRESHOLDS",
    "address_probabilities", "attend", "choose", "compact", "evidence_scores",
    "group_queries", "prepare", "select",
]
