"""Part 2: simulating PDEs. Capstone I pulls Part 1 together on the heat
equation, then Part 1's integrators, linear solvers and quadrature rules
turn into methods for problems that evolve in time, conserve a quantity or
settle into an equilibrium. The reading order is
numprog.chapters.by_part(2); the list below is by number.

One package per chapter, named after its notebook (notebooks/part2/<NN_name>.py):

    ch09_heat_equation               Capstone: the heat equation
    ch13_modelling                   Modelling and simulation
    ch14_time_integration            Time integration II
    ch15_finite_volumes              Conservation laws and finite volumes
    ch16_finite_elements             Finite elements
    ch17_flow                        Incompressible flow and turbulence
    ch30_dg_spectral                 Discontinuous Galerkin and spectral collocation
"""

__all__ = [
    "ch09_heat_equation",
    "ch13_modelling",
    "ch14_time_integration",
    "ch15_finite_volumes",
    "ch16_finite_elements",
    "ch17_flow",
    "ch30_dg_spectral",
]
