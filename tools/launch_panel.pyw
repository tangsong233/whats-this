"""Start Studio from a Windows shortcut, independent of its working directory."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from wt_live2d.panel.launcher import launch_studio

if __name__ == "__main__":
    sys.exit(launch_studio(projects_root=REPO_ROOT / "work" / "panel_projects"))
