"""rmfsc: RPA decoding of Reed--Muller codes on finite-state channels."""

from .rm import RMCode, interleave_positions, monomials, rm_dimension
from .decoders import RPADecoder

__all__ = ["RMCode", "RPADecoder", "interleave_positions", "monomials", "rm_dimension"]
__version__ = "0.1.0"
