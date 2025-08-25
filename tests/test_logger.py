from __future__ import annotations

import sys
from pathlib import Path
from nb_classification.utils.logging_setup import add_logger, _project_root

def main() -> int:
    logger = add_logger(add_file_handler=True, level=10, file_level=10)  # DEBUG + file
    logger.debug("debug: logger initialized for test")
    logger.info("info: running end-to-end logger test")
    logger.warning("warning: sample warning")
    logger.error("error: sample error")

    log_file = _project_root() / "data" / "logs" / "events.log"
    if not log_file.exists():
        print(f"❌ Log file not found: {log_file}", file=sys.stderr)
        return 1

    text = log_file.read_text(encoding="utf-8", errors="ignore")
    ok = "error: sample error" in text

    print(f"✅ Log file: {log_file}")
    print("— tail —")
    for line in text.strip().splitlines()[-10:]:
        print(line)

    if not ok:
        print("❌ Expected error line not found in log file.", file=sys.stderr)
        return 2

    print("✅ End-to-end logging test passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
