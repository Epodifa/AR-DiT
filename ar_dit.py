"""Backward-compatible imports for AoE-DiT (formerly AR-DiT).

New code should import AoE_DiT from aoe_dit.
"""
from aoe_dit import *  # noqa: F401,F403

AR_DiT = AoE_DiT
AR_DiT_XL_2 = AoE_DiT_XL_2
AR_DiT_XL_4 = AoE_DiT_XL_4
AR_DiT_L_2 = AoE_DiT_L_2
AR_DiT_B_2 = AoE_DiT_B_2
AR_DiT_S_2 = AoE_DiT_S_2
AR_DiT_models = {
    name.replace("AoE-DiT", "AR-DiT"): factory
    for name, factory in AoE_DiT_models.items()
}
