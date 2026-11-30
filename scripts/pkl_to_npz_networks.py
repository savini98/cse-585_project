#!/usr/bin/env python3
"""Convert a county's networkx .pkl contact networks to the compressed .npz edge lists that
transition.py._load_single_net prefers (same edges, same order). Verifies every file, then
removes the .pkl only with --remove-pkl.

    python scripts/pkl_to_npz_networks.py 13013 17037 [--remove-pkl]
"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data/networks/covid_output_p0")


def edges_of(pkl):
    df = pd.read_pickle(pkl)
    if hasattr(df, "edges"):
        df = pd.DataFrame(df.edges(), columns=["node1", "node2"])
    return np.asarray(df.values, dtype=np.int64)


def convert(pkl):
    npz = os.path.splitext(pkl)[0] + ".npz"
    e = edges_of(pkl)
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, edges=e)
    if not np.array_equal(np.load(tmp)["edges"], e):
        raise RuntimeError(f"verify failed: {pkl}")
    os.replace(tmp, npz)
    return len(e)


if __name__ == "__main__":
    remove = "--remove-pkl" in sys.argv
    for fips in [a for a in sys.argv[1:] if not a.startswith("--")]:
        pkls = sorted(glob.glob(f"{ROOT}/{fips}/mobility_networks/**/*.pkl", recursive=True))
        pkls = [p for p in pkls if "commute" not in os.path.basename(p)]
        with ProcessPoolExecutor(8) as ex:
            n = list(ex.map(convert, pkls, chunksize=4))
        print(f"{fips}: {len(pkls)} files, {sum(n):,} edges -> npz", flush=True)
        if remove:
            for p in pkls:
                os.remove(p)
