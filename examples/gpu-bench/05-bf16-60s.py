"""Start the 8-GPU stability test from a checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from benchmarks.stability.stress.bf16 import main

    main()
