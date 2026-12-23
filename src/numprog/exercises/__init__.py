"""Practice mode: generated hand-calculation exercises with worked solutions.

Every generator takes a seed and returns an Exercise: a question, the answer
fields a student fills in, and the solution step by step. The numbers are
chosen so the calculation stays pleasant on paper (small integers, exact
fractions). Most answers are computed by the package's own functions
(the tested modules of the chapters), so the checker agrees with the
implementation it practises. The others, among them all of chapters 30
and 31, are closed formulas in exact fractions. The tests run every
generator for many seeds and compare the closed formulas with the library.

All examples are generated; none is taken from lecture material.

Contents:
    data types      Field, Exercise
    checking        parse_number, check_field, Field.diagnose (typical
                    mistakes: a wrong answer that matches one gets a hint)
    generators      GENERATORS (by chapter), make, names, plus one function
                    per exercise type (heat_stability_limit, upwind_step_exercise, ...)
    worksheets      worksheet (Markdown or printable HTML with a separate
                    solution page), worksheet_pdf (the same sheet as PDF
                    bytes, no browser needed), and a command line:
                    python -m numprog.exercises --chapter 17 --count 6 --seed 1

Layout of the package:
    core                    Field, Exercise, parsing, checking, formatting
    scientific_computing    generators of chapters 9, 11 and 12
    pde                     generators of chapters 13-17
    hpc                     generators of chapters 18-20
    further                 generators of chapters 30 and 31
    registry                GENERATORS, names, make
    worksheet               worksheet, worksheet_exercises, main
    pdf                     worksheet_pdf, typeset_markdown (A4 layout)
    formula                 LaTeX math for the PDF: sizes, line breaks, matrices

Answer formats a student may type:
    numbers         3/4, -0.75, 1.5e-3, 2 - 3i (complex), with a relative
                    tolerance of 1e-3 for decimals (exact fractions always pass)
    bits            0100 0001 ... (spaces, '_' and '|' are ignored)
    hex             0x41A40000 or 41a40000
    vector          1, 0, -1 or 1/2 3/4 (commas, semicolons or spaces;
                    each entry compared like a number)
    permutation     3 1 2 (row order after pivoting, 1-based)
    choice          one word from a list (e.g. subnormal, yes), any case
"""

from numprog.exercises.core import (
    Exercise,
    Field,
    FieldKind,
    check_field,
    parse_number,
    parse_vector,
)
from numprog.exercises.further import (
    aca_rank_exercise,
    cheb_derivative_exercise,
    cheb_points_exercise,
    dg_mass_exercise,
    dg_time_step_exercise,
    fmm_counts_exercise,
    fmm_lists_exercise,
)
from numprog.exercises.hpc import (
    allreduce_cost_exercise,
    amdahl_exercise,
    brent_bound_exercise,
    cart_neighbours_exercise,
    coalescing_exercise,
    csr_exercise,
    dependence_exercise,
    false_sharing_exercise,
    fill_in_exercise,
    halo_exercise,
    interleaving_outcomes_exercise,
    occupancy_exercise,
    reductions_exercise,
    static_chunks_exercise,
)
from numprog.exercises.pde import (
    amplification_exercise,
    assemble_1d_exercise,
    bdf2_step_exercise,
    burgers_riemann_exercise,
    cfl_exercise,
    discrete_divergence_exercise,
    equilibrium_type_exercise,
    lbm_units_exercise,
    lmm_order_exercise,
    local_stiffness_exercise,
    mesh_count_exercise,
    mm1_metrics_exercise,
    p2_stiffness_exercise,
    pressure_correction_exercise,
    projection_dt_exercise,
    shallow_water_speeds_exercise,
    sir_threshold_exercise,
    upwind_step_exercise,
    wave_cfl_exercise,
)
from numprog.exercises.registry import GENERATORS, make, names
from numprog.exercises.scientific_computing import (
    cells_to_check_exercise,
    cic_weights_exercise,
    heat_stability_limit,
    heat_work_exercise,
    hilbert_index_exercise,
    implicit_heat_step,
    lj_force_pair_exercise,
    morton_decode_exercise,
    sfc_partition_exercise,
    thermostat_exercise,
)
from numprog.exercises.worksheet import main, worksheet, worksheet_exercises

__all__ = [
    "aca_rank_exercise",
    "allreduce_cost_exercise",
    "amdahl_exercise",
    "amplification_exercise",
    "assemble_1d_exercise",
    "bdf2_step_exercise",
    "brent_bound_exercise",
    "burgers_riemann_exercise",
    "cart_neighbours_exercise",
    "cells_to_check_exercise",
    "cfl_exercise",
    "cheb_derivative_exercise",
    "cheb_points_exercise",
    "check_field",
    "cic_weights_exercise",
    "coalescing_exercise",
    "csr_exercise",
    "dependence_exercise",
    "dg_mass_exercise",
    "dg_time_step_exercise",
    "discrete_divergence_exercise",
    "equilibrium_type_exercise",
    "Exercise",
    "false_sharing_exercise",
    "Field",
    "FieldKind",
    "fill_in_exercise",
    "fmm_counts_exercise",
    "fmm_lists_exercise",
    "GENERATORS",
    "halo_exercise",
    "heat_stability_limit",
    "heat_work_exercise",
    "hilbert_index_exercise",
    "implicit_heat_step",
    "interleaving_outcomes_exercise",
    "lbm_units_exercise",
    "lj_force_pair_exercise",
    "lmm_order_exercise",
    "local_stiffness_exercise",
    "main",
    "make",
    "mesh_count_exercise",
    "mm1_metrics_exercise",
    "morton_decode_exercise",
    "names",
    "occupancy_exercise",
    "p2_stiffness_exercise",
    "parse_number",
    "parse_vector",
    "pressure_correction_exercise",
    "projection_dt_exercise",
    "reductions_exercise",
    "sfc_partition_exercise",
    "shallow_water_speeds_exercise",
    "sir_threshold_exercise",
    "static_chunks_exercise",
    "thermostat_exercise",
    "upwind_step_exercise",
    "wave_cfl_exercise",
    "worksheet",
    "worksheet_exercises",
    "worksheet_pdf",
]


def __getattr__(name: str):
    """worksheet_pdf is loaded on first use: it needs matplotlib, which the
    exercises and the Markdown and HTML worksheets do not."""
    if name == "worksheet_pdf":
        from numprog.exercises.pdf import worksheet_pdf

        return worksheet_pdf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
