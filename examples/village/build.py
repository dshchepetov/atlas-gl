"""Generate the valley, bridge, houses and trees in separate memory lifetimes."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[1] / "cache" / "village"
out.mkdir(parents=True, exist_ok=True)
marker = out / "built.txt"
digest = hashlib.sha256()
for path in sorted(here.glob("*.py")) + [here / "valley.npz"]:
    digest.update(path.read_bytes())
assets = [
    out / (name + ext) for name in ["Meadow", "Town", "Stream", "Grove"] for ext in [".npz", ".png"]
]
if (
    "--force" not in sys.argv
    and marker.exists()
    and marker.read_text() == digest.hexdigest()
    and all(path.is_file() for path in assets + [out / "crossing.npy"])
):
    sys.exit(0)
marker.unlink(missing_ok=True)
for part in ["stage", "layers", "town", "fir"]:
    print("Building", part, flush=True)
    subprocess.run([sys.executable, "-B", str(here / (part + ".py"))], check=True)
# This segment enters the arch. Lower the ribbon just under the lintel.
route = np.load(out / "route.npy", allow_pickle=False)[1460:1817].copy()
gate = (route[:, 0] > 26) & (route[:, 0] < 46)
route[gate, 2] = np.minimum(route[gate, 2], 9.35)
np.save(out / "crossing.npy", route)
marker.write_text(digest.hexdigest())
