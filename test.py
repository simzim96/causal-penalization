"""
Legacy test file - redirects to the tests directory.

Run tests with: pytest tests/ -v
"""

import subprocess
import sys

if __name__ == "__main__":
    sys.exit(subprocess.call(["pytest", "tests/", "-v"]))
