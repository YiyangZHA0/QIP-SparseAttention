"""Direct Key index sampling for sparse attention, simulated with classical hardware."""
from .selector import choose, prepare, select
from .cache import compact
__all__ = ["choose", "compact", "prepare", "select"]
