from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ingest.config import load_settings
from ingest.db import apply_schema
from ingest.sync import sync_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ingest",
        description="Incremental PDF/Markdown ingestion into PostgreSQL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init_db = sub.add_parser("init-db", help="Apply db/schema.sql using DATABASE_ADMIN_URL")
    init_db.add_argument("--admin-url", default=None)

    sync = sub.add_parser("sync", help="Parse, hash, chunk, embed, and upsert sources")
    sync.add_argument("--tenant", required=True, help="Tenant id stamped on every row")
    sync.add_argument("--path", required=True, help="File or directory of PDF/Markdown sources")
    sync.add_argument("--force", action="store_true", help="Re-embed even if hashes match")
    sync.add_argument("--dry-run", action="store_true", help="Plan skip/embed/delete without writing")
    sync.add_argument("--headers", action="store_true", help="Enable contextual chunk headers")
    sync.add_argument("--watch", action="store_true", help="Re-sync on a polling interval")
    sync.add_argument("--interval", type=float, default=2.0, help="Watch polling interval in seconds")

    args = parser.parse_args(argv)

    if args.command == "init-db":
        settings = load_settings()
        apply_schema(args.admin_url or settings.database_admin_url)
        print("Schema applied.")
        return 0

    settings = load_settings(contextual_headers=True if args.headers else None)
    path = Path(args.path)

    def run_once() -> dict:
        stats = sync_path(
            tenant_id=args.tenant,
            path=path,
            settings=settings,
            force=args.force,
            dry_run=args.dry_run,
        )
        return stats.as_dict()

    if not args.watch:
        print(json.dumps(run_once(), indent=2))
        return 0

    print(f"Watching {path} every {args.interval}s", file=sys.stderr)
    try:
        while True:
            print(json.dumps(run_once(), indent=2))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
