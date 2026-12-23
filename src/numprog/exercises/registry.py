"""All exercise generators, by chapter: GENERATORS, names and make."""

from collections.abc import Callable

from numprog.exercises import (
    further,
    hpc,
    pde,
    scientific_computing,
)
from numprog.exercises.core import Exercise

_SECTIONS = (
    scientific_computing,
    pde,
    hpc,
    further,
)

# chapter -> {exercise name: generator}, chapters in ascending order
GENERATORS: dict[int, dict[str, Callable[[int], Exercise]]] = dict(
    sorted(
        (chapter, generators)
        for section in _SECTIONS
        for chapter, generators in section.GENERATORS.items()
    )
)


def names(chapter: int) -> list[str]:
    """Exercise names of a chapter, in display order."""
    return list(GENERATORS[chapter])


def make(name: str, seed: int = 0) -> Exercise:
    """Generate the exercise called `name` (from any chapter) with a seed."""
    for chapter in GENERATORS.values():
        if name in chapter:
            return chapter[name](int(seed))
    raise KeyError(f"no exercise {name!r}")
