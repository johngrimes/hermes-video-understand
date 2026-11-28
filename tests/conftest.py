"""Load the repository root as the `video_understand` package, the way Hermes imports a plugin directory."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if "video_understand" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "video_understand", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["video_understand"] = _module
    _spec.loader.exec_module(_module)
