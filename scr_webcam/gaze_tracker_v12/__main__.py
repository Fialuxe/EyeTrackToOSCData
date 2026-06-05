# =============================================================================
# file    : __main__.py
# role    : Allows running the package directly with:
#               python -m gaze_tracker_v12 --calibrate --preview
#           Python calls this file when the package is run as a module.
#           It simply delegates to main.main().
# =============================================================================
from .main import main
main()
