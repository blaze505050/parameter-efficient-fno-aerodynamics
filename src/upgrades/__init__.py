"""Future Work upgrade modules (Upgrades A, B, C, and Spectral Regularization)."""

from .surface_head import DualHeadSurfaceDecoder
from .skin_friction_head import SkinFrictionHead
from .streamfunction import StreamfunctionHead
from .physics_loss import PhysicsInformedLoss, relative_l2_loss
from .spectral_regularization import SobolevSpectralLoss
from .inverse_design import DifferentiableShapeOptimizer, DifferentiableTrimOptimizer, TailPlaneConfig

__all__ = [
    "DualHeadSurfaceDecoder",
    "SkinFrictionHead",
    "StreamfunctionHead",
    "PhysicsInformedLoss",
    "SobolevSpectralLoss",
    "relative_l2_loss",
    "DifferentiableTrimOptimizer",
    "DifferentiableShapeOptimizer",
    "TailPlaneConfig",
]
