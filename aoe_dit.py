"""Import-friendly entry point for the implementation in AoE-DiT.py.

Python import statements cannot contain hyphens; use:
    from aoe_dit import AoE_DiT
"""
from importlib import import_module as _import_module

_implementation = _import_module("AoE-DiT")
__all__ = [name for name in vars(_implementation) if not name.startswith("_")]
globals().update({name: getattr(_implementation, name) for name in __all__})
