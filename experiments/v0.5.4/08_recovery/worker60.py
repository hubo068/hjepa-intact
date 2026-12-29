"""Frozen V053 Full actor. Expose its last hidden state with its executed motion."""
import contextlib
import json
import sys
import numpy as np
from worker59 import Model59


def main():
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        model = Model59("Full", 601)
        hidden = []
        def hook(layer, inputs):
            hidden.append(inputs[0].detach().float().cpu().numpy())
        handle = model.model.control.actor[-1].register_forward_pre_hook(hook)
        print(json.dumps(dict(ready=True,sha=model.sha)),file=out,flush=True)
        for line in sys.stdin:
            rows=json.loads(line)
            hidden.clear()
            result=model.infer(rows)
            assert len(hidden)==1 and hidden[0].shape==(len(rows),1024)
            assert np.isfinite(hidden[0]).all()
            if any(19<=r["u"]<=22 for r in rows):
                result["hidden"]=hidden[0].tolist()
            print(json.dumps(result,allow_nan=False),file=out,flush=True)
        handle.remove()


if __name__=="__main__":
    main()
