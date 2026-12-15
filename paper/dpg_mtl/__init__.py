"""Pre-registered fractional-sink DPG components."""

from .gain import directional_gains
from .sinks import extract_native_fractional_sinks

__all__ = ["directional_gains", "extract_native_fractional_sinks"]
