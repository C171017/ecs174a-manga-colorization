"""Command-line export, isolated Git publish, and dashboard import."""
import argparse
import json
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--run-id", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--tracking-uri")
    export.add_argument("--include-test-runs", action="store_true")
    sync = commands.add_parser("sync")
    sync.add_argument("--run-id", required=True)
    sync.add_argument("--tracking-uri")
    sync.add_argument("--watch", action="store_true")
    sync.add_argument("--interval", type=int, default=60)
    ingest = commands.add_parser("import")
    ingest.add_argument("--directory", required=True)
    ingest.add_argument("--allow-test-data", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "import":
            from .delivery import DashboardClient
            print(json.dumps(DashboardClient().import_directory(
                args.directory, allow_test_data=args.allow_test_data)))
        elif args.command == "export":
            from .exporter import export_run
            print(export_run(args.run_id, args.output, uri=args.tracking_uri,
                             include_test_runs=args.include_test_runs))
        else:
            if args.interval < 10:
                parser.error("Publish interval must be at least 10 seconds")
            from .publisher import publish_run
            from .logger import client_for
            while True:
                try:
                    print(json.dumps(publish_run(args.run_id, uri=args.tracking_uri)), flush=True)
                    if not args.watch:
                        break
                    if client_for(args.tracking_uri).get_run(args.run_id).info.status in ("FINISHED", "FAILED", "KILLED"):
                        # Training may have ended after the export began. Fetch
                        # once more so the final status cannot be left running.
                        print(json.dumps(publish_run(args.run_id, uri=args.tracking_uri)), flush=True)
                        break
                except Exception as error:
                    if not args.watch:
                        raise
                    print(f"Publish failed ({type(error).__name__}); retrying after interval.", file=sys.stderr, flush=True)
                time.sleep(args.interval)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
