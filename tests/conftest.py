# Let tests import the modules in scripts/ (like a path alias in a JS bundler config).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
