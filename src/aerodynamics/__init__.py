"""Aerodynamic geometry, wall sampling, parametric NACA4, and wing-tail coupling."""

from .geometry import (
    AirfoilSurfaceGeometry,
    compute_aero_coefficients_from_field,
    compute_signed_wall_distance,
    integrate_surface_coefficients,
    naca0012_half_thickness,
    naca0012_surface_nodes,
    sample_surface_from_grid,
)
from .naca_parametric import (
    build_naca4_surface_geometry,
    compute_naca4_sdf_torch,
    naca4_surface_nodes_np,
)
from .wing_tail import (
    WingTailGeometry,
    compute_static_margin,
    compute_wing_tail_loads,
)

__all__ = [
    "AirfoilSurfaceGeometry",
    "compute_aero_coefficients_from_field",
    "compute_signed_wall_distance",
    "integrate_surface_coefficients",
    "naca0012_half_thickness",
    "naca0012_surface_nodes",
    "sample_surface_from_grid",
    "build_naca4_surface_geometry",
    "compute_naca4_sdf_torch",
    "naca4_surface_nodes_np",
    "WingTailGeometry",
    "compute_static_margin",
    "compute_wing_tail_loads",
]
