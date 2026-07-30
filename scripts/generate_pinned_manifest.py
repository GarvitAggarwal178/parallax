#!/usr/bin/env python
"""P2-7: generate requirements.txt programmatically -- never hand-typed.
Diffs pip's installed-distribution metadata against each package's own
runtime __version__ attribute and reports any mismatch (pip metadata can
strip local version segments, e.g. torch's CUDA build tag, that the
runtime attribute preserves and that actually identifies the installed
build).

Run and commit the output whenever a direct dependency's version changes;
this script is the source of truth, not the checked-in requirements.txt.
"""
from __future__ import annotations

import importlib
import importlib.metadata as md
from pathlib import Path

# (pip distribution name, importable module name)
DIRECT_DEPS = [
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("vllm", "vllm"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("PyYAML", "yaml"),
    ("datasets", "datasets"),
]


def main() -> None:
    print(f"{'package':15s} {'pip-metadata':18s} {'runtime __version__':22s} {'match'}")
    lines = []
    mismatches = []
    for pip_name, import_name in DIRECT_DEPS:
        meta_v = md.version(pip_name)
        mod = importlib.import_module(import_name)
        runtime_v = getattr(mod, "__version__", None)
        pin = runtime_v if runtime_v else meta_v
        if runtime_v and runtime_v != meta_v:
            mismatches.append((pip_name, meta_v, runtime_v))
        print(f"{pip_name:15s} {meta_v:18s} {str(runtime_v):22s} {runtime_v == meta_v}")
        lines.append(f"{pip_name}=={pin}")

    if mismatches:
        print(f"\n{len(mismatches)} mismatch(es) between pip metadata and runtime __version__ (pinned using runtime, since that identifies the actual installed build):")
        for pip_name, meta_v, runtime_v in mismatches:
            print(f"  {pip_name}: pip-metadata={meta_v!r} vs runtime={runtime_v!r}")

    out_path = Path("requirements.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
