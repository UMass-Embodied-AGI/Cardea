from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
FASTWAM_SRC = REPO_ROOT / "thirdparty" / "fastwam" / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from thirdparty.fastwam.scripts.preprocess_action_dit_backbone import main


if __name__ == "__main__":
    main()
