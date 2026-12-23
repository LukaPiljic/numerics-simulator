"""Chapter 3.6: Shared memory and GPUs: races, schedules, SIMT.

Notebook: notebooks/part3/20_shared_memory.py

Modules:
    concurrency  shared memory: races, locks, barriers, false sharing,
                 OpenMP loop schedules
    gpu          SIMD lanes, SIMT warps, coalescing, occupancy

Import the modules themselves, e.g.
``from numprog.part3.ch20_shared_memory import concurrency``.
"""

__all__ = [
    "concurrency",
    "gpu",
]
