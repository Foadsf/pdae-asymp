"""Import this first: the scripts here use the package of their own checkout, not an installed one."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))
