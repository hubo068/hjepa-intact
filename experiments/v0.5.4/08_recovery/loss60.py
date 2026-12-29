"""Observation-only closed-jaw loss detector, one instance per attempt.

The two narrow bands below are specific to this simulator and pickup
controller. They are measured aperture *readings*, not physical force.
Do not transfer these thresholds to another arm or to hardware unchanged.
"""
from collections import deque

from gripplus59 import GripPlus59


# Rounded median terminal jaw of empty grasps in the first 30 old v054c
# layouts. See eval_loss60.py for the measurement, units as in GripPlus59.
# Red has no suitably narrow reference; require image motion there instead.
EMPTY_JAW = (None, 1.90001, 1.88001)


class Loss60(GripPlus59):
    """Same step(u, state, ims) and replay API as GripPlus59."""

    def __init__(self, a, c):
        super().__init__(a, c)
        self._elevated = deque(maxlen=4)
        self._loaded = False

    def _update(self, u, z, jaw, score, gap, nearest, offset_y, pad, edge, usable):
        out = super()._update(u, z, jaw, score, gap, nearest, offset_y, pad, edge, usable)
        e = out["evidence"]
        band = EMPTY_JAW[self.c]
        residual = None if band is None else float(jaw - band)
        # Reset support when a low hand or a missing wrist breaks continuity.
        # In particular, descent onto the table can unload an intact grasp.
        high = bool(u >= 17 and z >= 45. and jaw < 3.2 and usable)
        h = self._elevated
        if high:
            h.append((float(jaw), bool(score >= .55 and gap >= 45.),
                      bool(20. <= nearest < 150. and offset_y >= 20.)))
        else:
            h.clear()
            self._loaded = False
        contraction = 0. if not h else float(max(r[0] for r in h) - jaw)
        mode = None
        if band is not None and len(h) >= 2:
            prev = h[-2][0] - band
            # A load adds a small positive residual. Demand two measurements
            # and earlier visual lift evidence to distinguish slip from miss.
            if (self._lifted and .00065 <= prev <= .003
                    and .00065 <= residual <= .003):
                self._loaded = True
            if abs(prev) <= .00060 and abs(residual) <= .00015:
                mode = "unloaded_after_grip" if self._loaded else "unloaded_no_grip"
        if band is None and len(h) == 4 and self._lifted:
            # During transport, the paper may make the wrist look fully
            # colored after loss. Neither a distant centroid nor aperture
            # change alone is reliable. Require a downward shift in the local
            # mask and an actual distant detection in the recent window.
            if (any(r[1] for r in h) and any(r[2] for r in h)
                    and offset_y > 32. and .0008 < contraction < .003
                    and jaw <= h[-2][0]):
                mode = "downward_shift_and_contraction"
        old = out["label"]
        e.update(base_label=old, base_reason=e["reason"], jaw_residual=residual,
                 measured_load=bool(self._loaded), high_ticks=len(h),
                 jaw_contraction=contraction, loss_cue=mode)
        # Never remove an existing alarm. The advisory window is unchanged.
        if u >= 20 and mode and not out["recover"]:
            out["label"] = "empty" if mode == "unloaded_no_grip" else "slip"
            out["recover"] = True
            e["reason"] = mode
        return out
