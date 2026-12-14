"""Let the tests import their shared helpers (`machine`) when run as `python -m unittest tests.test_x`."""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
