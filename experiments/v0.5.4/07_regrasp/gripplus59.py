"""Causal advisory grip checks, reusing Grip59's measured RGB/state features.

One instance per attempt. No observations from another slot or a future
packet. The verifier never sees commands, branch type or simulator labels.
"""
from verifygrip59 import Grip59


class GripPlus59(Grip59):
    def __init__(self, a, c):
        super().__init__(a, c)
        self._bottom = None
        self._seen_low = False
        self._lift_ticks = self._wrist_ticks = self._open_ticks = self._far_ticks = 0
        self._lifted = False
        self._opened_after_lift = False
        self._peak_seen = None

    def _update(self, u, z, jaw, score, gap, nearest, offset_y, pad, edge, usable):
        old = super()._update(u, z, jaw, score, gap, nearest, offset_y, pad, edge, usable)
        e = old["evidence"]
        closed = jaw < 3.2
        colored = bool(usable and (pad >= .08 or edge >= .18))
        strong_far = bool(score >= .82 and gap >= 90.)
        ambiguous_front = score < .45 or gap <= 35.
        # During approach an open jaw hovering over the block is not contact.
        if u >= 14 and closed and z <= 30.:
            self._bottom = z if self._bottom is None else min(self._bottom, z)
            self._seen_low |= colored or nearest < 22.
        raised = (self._bottom is not None and closed and z >= 24.
                  and z - self._bottom >= 15.)
        self._lift_ticks = self._lift_ticks + 1 if raised else 0
        self._wrist_ticks = self._wrist_ticks + 1 if u >= 14 and closed and colored else 0
        self._open_ticks = self._open_ticks + 1 if u >= 15 and jaw >= 3.5 and z >= 35. else 0
        self._far_ticks = self._far_ticks + 1 if u >= 15 and strong_far else 0
        if self._lift_ticks >= 2 and self._seen_low and (self._wrist_ticks >= 2 or self._retained):
            self._lifted = True
        if self._lifted and raised:
            self._peak_seen = z if self._peak_seen is None else max(z, self._peak_seen)
        if self._open_ticks >= 2 and self._lifted:
            self._opened_after_lift = True
        fall = 0. if self._peak_seen is None else max(0., self._peak_seen - z)

        # Above the matching paper the broad front-mask centroid moves
        # away from the fingers. Require current wrist evidence, local
        # color and retained lift history before overlooking that shift.
        overlap = (u >= 24 and nearest <= 25. and score < .45
                   and abs(offset_y) >= 27. and self._wrist_ticks >= 2)
        supported = (closed and self._lifted and not self._opened_after_lift
                     and self._wrist_ticks >= 2 and ambiguous_front
                     and (nearest <= 35. or score < .45))
        # A visible distant candidate alone can be a distractor. Require
        # loss of wrist support, a released jaw, or a failed low approach.
        far = self._far_ticks >= 3 and (not colored or self._bottom is None or self._opened_after_lift)
        loss = old["recover"] or far or self._open_ticks >= 2
        label, reason = "unknown", "insufficient_evidence"
        if u < 18:
            reason = "await_lift"
        elif loss:
            prior_grip = self._lifted and (self._opened_after_lift or (self._retained and self._bottom <= 20.))
            label = "slip" if prior_grip else "empty"
            reason = ("open_above_table" if self._open_ticks >= 2 else
                      "persistent_far" if far else "visible_separation")
        elif supported:
            if z <= 35. and fall >= 18.:
                label, reason = "dip", "descended_with_wrist_evidence"
            elif z >= 24.:
                label, reason = "held", "paper_overlap" if overlap else "retained_wrist"
        elif self._bottom is not None and not self._opened_after_lift and not strong_far:
            label, reason = old["label"], e["reason"]
        e.update(reason=reason, low_contact=self._seen_low, lift_seen=self._lifted,
                 open_ticks=self._open_ticks, far_ticks=self._far_ticks,
                 wrist_ticks=self._wrist_ticks, overlap=bool(overlap), supported_fall_mm=fall)
        return dict(label=label, recover=label in ("empty", "slip"), evidence=e)


def replay_evidence(a, c, evidence):
    """Offline replay of a single attempt. Pass only the archived evidence
    dictionaries in packet order, truncated at the original intervention.
    A short stream without an alert is censored, never treated as success.
    """
    monitor = GripPlus59(a, c)
    out = []
    for u, e in enumerate(evidence):
        gap = e["gap_mm"] if e["gap_mm"] is not None else 150.
        verdict = monitor._update(u, e["height_mm"], e["jaw"], e["front_score"],
                                  gap, e["nearest_mm"], e["offset_y_mm"],
                                  e["pad"], e["edge"], e["wrist_valid"])
        out.append(verdict)
        if u >= 20 and verdict["recover"]:
            break
    alert = len(out) >= 21 and out[-1]["recover"]
    return dict(rows=out, alarm_u=len(out)-1 if alert else None,
                censored=not alert and len(out)<33)
