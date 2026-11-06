"""Run the unmodified TinyCNN C trainer, then allow bounded preview delivery.

Install beside tinycnn_c and preview_completion_hook.py. Replace only the owned
launcher's `-m tinycnn_c.run train` with `-m manga_sync_runner train`. The trainer
package's original bytes and code-hash based checkpoint compatibility are kept.
"""
from pathlib import Path
import json
import math
import runpy
import sys
import time


def _single_option(args, name):
    values = []
    for index, argument in enumerate(args):
        if argument == name and index + 1 < len(args):
            values.append(args[index + 1])
        elif argument.startswith(name + "="):
            values.append(argument.split("=", 1)[1])
    return values[0] if len(values) == 1 else None


def main():
    args = list(sys.argv[1:])
    out = deadline = None
    if args and args[0] == "train":
        try:
            path = _single_option(args, "--out")
            minutes = float(_single_option(args, "--max-minutes"))
            if path is not None and math.isfinite(minutes) and minutes > 0:
                out = Path(path).resolve()
                # Capture before runpy/imports; this is conservative relative to
                # the trainer's later deadline and never resets its runtime grant.
                deadline = time.monotonic() + minutes * 60
        except (TypeError, ValueError, OSError):
            pass  # The original trainer owns argument errors.
    already_finished = out is not None and (out / "result.json").exists()
    succeeded = False
    try:
        runpy.run_module("tinycnn_c.run", run_name="__main__", alter_sys=True)
        succeeded = True
    finally:
        # Failed trainer execution, diagnostics, stale output, and exhausted
        # budgets never incur a completion wait or hide the original exception.
        if succeeded and out is not None and deadline is not None and not already_finished:
            try:
                if (not (out / "failure.json").exists()
                        and time.monotonic() < deadline - 15
                        and json.loads((out / "result.json").read_text()).get("status") == "complete"):
                    from preview_completion_hook import wait_for_preview_delivery
                    wait_for_preview_delivery(out, deadline, max_seconds=75)
            except Exception:
                pass  # Delivery cannot turn successful training into failure.


if __name__ == "__main__":
    main()
