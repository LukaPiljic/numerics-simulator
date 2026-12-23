"""Chapter 2.7: Discontinuous Galerkin and spectral collocation.

Notebook: notebooks/part2/30_dg_spectral.py

Modules:
    dg                    modal discontinuous Galerkin for 1D conservation
                          laws: Legendre basis, upwind/central fluxes, SSP-RK,
                          minmod limiter, CFL limits
    spectral_collocation  Chebyshev and Fourier differentiation matrices,
                          Chebyshev collocation for Poisson in 1D and 2D
"""

__all__ = ["dg", "spectral_collocation"]
