"""Set up imports for AgreeWise tests run from a source checkout."""

import sys
from pathlib import Path

# Make the package under src/ importable without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
