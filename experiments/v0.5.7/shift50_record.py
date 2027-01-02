"""Keep the original front-camera recording, with one later world-pose write."""
from unittest.mock import patch

import shift_record as early

KEY = "v057_shift50"
JOBS = early.JOBS
EVENT = dict(early.EVENT, step=50)
SCHEDULE = dict(early.SCHEDULE, step=EVENT["step"])


def main():
    with patch.object(early, "KEY", KEY), patch.object(early, "EVENT", EVENT):
        early.main()


if __name__ == "__main__":
    main()
