"""One-click launcher for HMT Enterprise AI Intelligence & Decision Platform."""

from pathlib import Path
import sys
import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hmt_platform.core.config import settings


if __name__ == "__main__":
    uvicorn.run(
        "hmt_platform.api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )
