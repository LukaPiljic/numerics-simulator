"""Precompute the lid-driven cavity at Re = 1000 for chapter 17 (about 1 min).

The browser cannot afford the ~5,500 projection steps or the ~23,000
lattice Boltzmann steps of these runs, so the notebook loads the results
from numprog/data/flow/cavity_re1000.csv and
numprog/data/flow/lbm_cavity_re1000.csv (numprog/data itself holds only
benchmark tables).

    uv run python scripts/make_flow_data.py            # both runs
    uv run python scripts/make_flow_data.py --only lbm # one of them
"""

import argparse
from pathlib import Path

from numprog.part2.ch17_flow import flow as fl
from numprog.part2.ch17_flow import lbm

RE, N, GAMMA = 1000, 64, 0.3


DATA = Path(__file__).resolve().parent.parent / "src/numprog/data/flow"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("projection", "lbm"))
    only = parser.parse_args().only
    if only in (None, "projection"):
        res = fl.lid_driven_cavity(RE, N, T=60.0, gamma=GAMMA, steady_tol=1e-4)
        out = DATA / f"cavity_re{RE}.csv"
        fl.write_cavity(res, RE, GAMMA, out)
        print(f"wrote {out} (t = {res.state.t:.1f}, {len(res.steps)} steps)")
    if only in (None, "lbm"):
        run = lbm.lbm_cavity(RE, N, T=60.0, U=0.1, steady_tol=1e-6, record_every=200)
        out = DATA / f"lbm_cavity_re{RE}.csv"
        lbm.write_centerline(run, out)
        print(f"wrote {out} ({run.steps} steps, t = {run.convective_times:.1f})")


if __name__ == "__main__":
    main()
