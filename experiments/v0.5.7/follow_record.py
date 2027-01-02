"""Use TrackingRule with the same single-view recording and external event."""
import os
from unittest.mock import patch

from shift50_record import early, EVENT

KEY = "v057_follow"


def main():
    stage = os.environ["HJ_TASK_ID"]
    assert os.environ["HJ_RUN_ID"] == KEY and stage in ("baseline","follow")
    capture = early.hl_record.record

    def run(sim,policy,out):
        if stage == "baseline":
            return early.inject(sim,out,capture,policy)
        # Import the versioned copy only after Isaac has installed src on sys.path.
        import hl_c
        import follow_policy
        with patch.object(hl_c,"Rule",follow_policy.TrackingRule):
            early.inject(sim,out,capture,policy)

    with patch.object(early,"EVENT",EVENT),patch.object(early.hl_record,"record",run):
        early.hl_record.main()


if __name__ == "__main__":
    main()
