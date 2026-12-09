"""Compatibility entry point for importing the corrected ESA supplement."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("import_esa_properties.py")), run_name="__main__")
