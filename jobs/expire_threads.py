"""Nightly cleanup: delete expired thread state (30-day retention) and old
Slack retry-dedupe rows.

Schedule it with your host's cron, e.g.  0 4 * * *  python -m jobs.expire_threads
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bot.config import Config  # noqa: E402
from bot.store import make_store  # noqa: E402


def main() -> None:
    config = Config.from_env()
    if not config.database_url:
        sys.exit("DATABASE_URL is required.")
    counts = make_store(config.database_url).expire()
    print("deleted:", ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
