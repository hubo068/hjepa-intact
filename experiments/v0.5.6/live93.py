"""Robot92 deployment, including the standardized plan actually consumed."""
import torch
from unittest.mock import patch

from baseline62 import digest
from design65 import PROJECT
from schedule68 import checkpt
import original90
import robot92


def load_actor(j, device="cpu"):
    # The Isaac process starts inside runtime/isaac04/sim. Do not change its cwd.
    assert j["dir"] == robot92.FIT and j["policy"] in robot92.ONLINE
    assert j["key"] == robot92.key92(j["policy"], j["training"])
    assert j["use"] == robot92.MODE.get(j["policy"], "one")
    path = checkpt(j)
    assert digest(path) == j["weights"]
    with patch.object(original90, "AUTHOR", PROJECT / original90.AUTHOR):
        model = robot92.restore92(path, device)
    assert model.name == ("Hand" if j["policy"] in robot92.MODE else j["policy"])
    return model


class Actor:
    def __init__(self, j, device):
        # Keep the visual frontend and Isaac on GPU. Use the same CPU path
        # for every low-level actor and for independent five-block replay.
        self.net = load_actor(j, "cpu")
        self.mode = j["use"]
        self.cache = self.last_plan = None
        self.traces = []

    @torch.inference_mode()
    def __call__(self, **x):
        x = {k: v.cpu() for k, v in x.items()}
        y, ref, self.cache, plan, index = robot92.step92(self.net, x, self.cache, self.mode)
        n = len(y)
        assert y.shape == ref.shape == (n, 5, 14) and plan.shape == (n, 5, 70)
        assert index == (0 if self.mode == "one" else len(self.traces) % 2)
        if index:
            assert torch.equal(plan, self.last_plan)
        self.last_plan = plan.clone() if self.mode != "one" and index == 0 else None
        self.ref = ref
        correction = y - ref
        row = dict(index=x["ids"], unit=x["skills"], correction=correction, plan=plan,
                   chosen_index=x["ids"].new_full((n,), index))
        self.traces.append({k: v.detach().cpu().numpy().copy() for k, v in row.items()})
        return y, correction, None, None, ref

    def reference(self, ids, goals):
        return self.ref
