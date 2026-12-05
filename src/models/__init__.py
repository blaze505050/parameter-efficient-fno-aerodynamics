"""SAROD 2026 baseline FNO architectures and v2 model wrappers."""

from .spectral_layers import (
    DenseSpectralConv2d,
    HybridTuckerSpectralConv2d,
    SPARKSpectralConv2d,
)
from .fno import (
    SARODFNO,
    DenseFNO,
    HybridTuckerFNO,
    SPARKFNO,
    count_parameters,
    build_sarod_model,
)
from .fno_v2 import SARODFNOv2
from .baselines import (
    PODSurrogate,
    PureLocalConvFNO,
    PureTuckerFNO,
    build_shrunk_dense_fno,
)

__all__ = [
    "DenseSpectralConv2d",
    "HybridTuckerSpectralConv2d",
    "SPARKSpectralConv2d",
    "SARODFNO",
    "SARODFNOv2",
    "DenseFNO",
    "HybridTuckerFNO",
    "SPARKFNO",
    "PODSurrogate",
    "PureLocalConvFNO",
    "PureTuckerFNO",
    "build_shrunk_dense_fno",
    "count_parameters",
    "build_sarod_model",
]
