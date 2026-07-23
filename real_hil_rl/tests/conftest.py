"""pytest bootstrap: put the tests/ dir on sys.path so sibling helper modules
(``fake_gateway``, ``helpers``) import flatly regardless of pytest's import mode."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
