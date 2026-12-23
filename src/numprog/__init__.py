"""numprog: from-scratch implementations of core numerical algorithms.

This is the package of numerics-simulator, Parts 2 and 3 of the course. The code
follows the course: one package per part, and in it one package per chapter,
named after the chapter's notebook. A chapter's package holds the modules that
chapter introduces; later chapters import them from there.

    part2         Part 2 · Simulating PDEs (Capstone I, 13-17, 30)
    part3         Part 3 · Trees, particles and parallel machines
                  (11, 12, 18-20, 31)
    part1         modules copied from numerics-explorer (docs/COPIED.md)

numprog.chapters has the reading order.

Import a module from its chapter, for example::

    from numprog.part1.ch06_iterative_methods import iterative as it
    from numprog.part2.ch09_heat_equation import heat

``help(numprog.part2)`` lists the chapters, ``help(numprog.part2.ch17_flow)``
the modules of one chapter, and ``numprog info 17`` prints the modules,
tests and notebook of chapter 17.

Next to the parts, at the top level:

    viz           shared plotting helpers and the color roles
    exercises     generated practice exercises and printable worksheets
    chapters      the table of contents (chapter -> notebook, modules, tests)
    cli           the ``numprog`` command (list, info, open, test, worksheet)

The notebooks in ``notebooks/part2/`` and ``notebooks/part3/`` only import from
this package.
"""

__version__ = "0.1.0"
