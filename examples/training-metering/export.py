"""Package the opt-in startup hook and meter as a single PYTHONPATH entry."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New ZIP file for the training host")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    package = here.parents[1] / "metering"
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        bundle.write(here / "sitecustomize.py", "sitecustomize.py")
        for module in ("__init__", "runtime", "probe", "layouts", "counting", "distributed"):
            bundle.write(package / f"{module}.py", f"metering/{module}.py")


if __name__ == "__main__":
    main()
