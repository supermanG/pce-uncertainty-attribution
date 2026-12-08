"""Published-behavior switch.

The code defaults to the behavior fixed after publication (see CHANGES.md). Setting the
environment variable UQGFN_PUBLISHED=1, or running `python run_all.py --published`,
restores the behavior that produced the numbers printed in the published article
(Nature Machine Intelligence, doi 10.1038/s42256-026-01340-7).
"""
import os


def published() -> bool:
    return os.environ.get("UQGFN_PUBLISHED", "0") == "1"
