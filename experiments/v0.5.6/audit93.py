"""Replay one decision at a time on CPU, then verify projection and native IK.

The replay never passes future features, recorded plans, scores or object truth to
the actor. All numbers used for scoring come from the physical trace via audit66.
"""
import json
import numpy as np


def close(x, y, atol, rtol=0.):
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol, equal_nan=False)
    return float(np.max(np.abs(x-y)))


def check_decisions(mode, x, decision, raw, base):
    """Check packet identity and the deferred plan *before* any score is accepted."""
    assert mode in ("one", "two", "copy")
    n, length = x["ids"].shape[:2]
    plan, index = decision["plan"], decision["chosen_index"]
    assert plan.shape == (n, length, 5, 70) and np.isfinite(plan).all()
    assert index.shape == (n, length) and np.issubdtype(index.dtype, np.integer)
    assert raw.shape == base.shape == decision["correction"].shape == (n, length, 5, 14)
    np.testing.assert_array_equal(decision["index"], x["ids"])
    np.testing.assert_array_equal(decision["unit"], x["skills"])
    expected = np.arange(length) % (1 if mode == "one" else 2)
    np.testing.assert_array_equal(index, np.broadcast_to(expected, index.shape))
    if mode != "one":
        np.testing.assert_array_equal(plan[:, 1::2], plan[:, :-1:2])
    close(base + decision["correction"], raw, 1.e-6)
    return np.bincount(index.ravel(), minlength=2).tolist()


def selected_action(plan, index, mean, std):
    """Independent conversion of the selected standardized packet to physical units."""
    n, length = index.shape
    assert mean.shape == std.shape == (14,) and np.isfinite(std).all() and (std > 0).all()
    value = plan[np.arange(n)[:, None], np.arange(length)[None, :], index]
    return value.reshape(n, length, 5, 14) * std + mean


def check_safety(project, trace, previous, decoded, sent, obs):
    """Apply the shared projector sequentially, beginning with settling command 20."""
    n, length = decoded.shape[:2]
    assert len(trace) == n*(length+4)
    for i in range(n):
        last = previous[i].copy()
        for q in range(length):
            command, flags = project(last, decoded[i, q])
            close(command, sent[i, q], 1.e-7)
            last = command[-1]
            row = trace[n*(q+4)+i]
            assert (row["q"], row["i"], row["safe"]) == (q+4, i, flags)
            for key, label in (("ids", "token"), ("skills", "skills"), ("goals", "goals")):
                np.testing.assert_array_equal(obs[key][i, q], row["meta"][label])


def replica(m, mode, obs, decision, raw, base):
    """Check that the selected plan predicts the logged action, even on queued calls."""
    import torch
    import robot92

    plan, index = decision["plan"], decision["chosen_index"]
    if m.name in robot92.BASELINES:
        assert mode == "one" and np.count_nonzero(plan) == 0
        decoded_error = None
    else:
        stats = robot92.stats92(m)
        prefix = "absolute_" if m.absolute else ""
        mean, std = [stats[prefix+k].detach().numpy() for k in ("mean", "std")]
        if m.absolute:
            assert np.count_nonzero(base) == 0
        correction = selected_action(plan, index, mean, std)
        decoded_error = close(base + correction, raw, 1.e-6)
    cache = prior = None
    actor_error = ref_error = plan_error = 0.
    for q in range(raw.shape[1]):
        current = {k: torch.as_tensor(v[:, q], dtype=torch.long if k in ("ids", "skills")
                                      else torch.float32) for k, v in obs.items()}
        y, ref, cache, predicted, which = robot92.step92(m, current, cache, mode)
        assert (index[:, q] == which).all()
        if which:
            assert torch.equal(prior, predicted)
        prior = predicted.clone() if mode != "one" and not which else None
        actor_error = max(actor_error, close(y.numpy(), raw[:, q], 1.e-4, 1.e-4))
        ref_error = max(ref_error, close(ref.numpy(), base[:, q], 1.e-5, 1.e-5))
        plan_error = max(plan_error, close(predicted.numpy(), plan[:, q], 1.e-4, 1.e-4))
    return dict(actor=actor_error, reference_error=ref_error, plan_error=plan_error,
                selected_error=decoded_error)


def audit(j, anchors):
    from audit66 import evaluate
    from assess67 import native_error
    from baseline62 import digest
    from design65 import PROJECT, read
    from live93 import load_actor
    from net65 import INPUT
    from pick51 import project
    from sensor65 import signal

    d = PROJECT/"runs"/j["run"]
    src = PROJECT/"runs"/j["anchor"]
    assert digest(src/"tx62.npz") == j["tx_sha"]
    assert read(src/"config.json")["job"]["seeds"] == j["seeds"]
    assert len(set(j["seeds"])) == len(j["seeds"]) == 10 and not j["recovery"]
    rec = evaluate(j)
    m = load_actor(j)
    with np.load(d/"deployed.npz") as z, np.load(d/"decisions.npz") as y, np.load(d/"state.npz") as st:
        x = {k: z[k] for k in INPUT}
        decision = {k: y[k] for k in ("index", "unit", "plan", "chosen_index", "correction")}
        sent, decoded, raw, base = [z[k] for k in ("sent", "decoded", "raw", "affine")]
        assert all(v.shape[:2] == (10, 114) for v in x.values())
        assert raw.shape == decoded.shape == sent.shape == (10, 114, 5, 14)
        previous = st["commands"][19]
        native = native_error(z["native"], sent, st["links"][20:, :, 0])
        assert all(a < tol for a, tol in zip(native, (.01, .001, .00001)))
    # Audit66 rechecks active IDs. Check the matching fixed skills for every arm.
    expected = np.stack([signal(q)[1] for q in range(4, 118)])
    np.testing.assert_array_equal(x["skills"], np.where(x["ids"] > 0, expected, 0))
    initial = anchors.setdefault(j["anchor"], {k: v[:, 0].copy() for k, v in x.items()})
    first = {k: float(np.abs(v[:, 0].astype(float)-initial[k]).max()) for k, v in x.items()}
    assert all(first[k] < 1.e-6 for k in ("robot", "prev", "ids", "skills"))
    selected = check_decisions(j["use"], x, decision, raw, base)
    rec.update(replica(m, j["use"], x, decision, raw, base))
    trace = [json.loads(line) for line in (d/"trace.jsonl").read_text().splitlines()]
    check_safety(project, trace, previous, decoded, sent, x)
    # Relative to the supplied base only. For Abs that base is exactly zero.
    used = (abs(raw-base) > 1.e-6).reshape(-1, 70).sum(0)
    rec.update(use=j["use"], native=native, selected=selected, first=first, used=used.tolist(),
               axes=int((used > 0).sum()))
    for k in ("decisions.npz", "trace.jsonl"):
        rec["source"][k] = digest(d/k)
    return rec


def verify(jobs):
    import torch
    torch.set_num_threads(2)
    anchors, records, seen = {}, [], set()
    with torch.inference_mode():
        for j in jobs:
            assert j["run"] not in seen
            seen.add(j["run"])
            records.append(audit(j, anchors))
            print("verified", j["run"], flush=True)
    assert records
    return dict(records=records)
