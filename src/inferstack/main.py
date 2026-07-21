import logging

import uvicorn

from .app import create_app
from .config import get_settings

app = create_app()


def run() -> None:
    """Start Uvicorn with one worker so admission state remains authoritative.

    Scale-out deployments should run multiple complete gateway/model replicas behind
    a load balancer or replace the process-local queue with shared admission control.
    """
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    uvicorn.run(
        "inferstack.main:app", host="0.0.0.0", port=8080, log_level=settings.log_level.lower()
    )


if __name__ == "__main__":
    run()
"""Process entry point for the single-worker InferStack gateway."""
