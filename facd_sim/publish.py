"""Collect generated files, preserving the experiment subdirectories."""
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:3])
counts = {"data": 0, "figs": 0}
for item in sys.argv[3:]:
    base, prefix = item.split("=")
    base = Path(base)
    if not base.is_dir():
        raise FileNotFoundError(base)
    for path in base.rglob("*"):
        if not path.is_file() or (source / path).exists():
            continue
        if path.suffix in {".so", ".pyc"} or "__pycache__" in path.parts:
            continue
        group = "figs" if path.suffix in {".pdf", ".png", ".svg"} else "data"
        relative = path.relative_to(base)
        if group == "figs" and relative.parent == Path("figures"):
            relative = Path(path.name)
        dest = target / group / prefix / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(path, dest)
        counts[group] += 1
if not all(counts.values()):
    raise RuntimeError(counts)
print(counts)
