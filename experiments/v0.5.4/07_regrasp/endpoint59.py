"""Additional independent endpoint seeds. Run at project root with only GPU 3 visible."""
from pathlib import Path
import hashlib
import time
import os

import numpy as np
import torch
import endpoint58 as protocol
from endpoint58 import prior, sha, require

OUT = Path("runs/v054c_endpoint/summary.json")
W = Path("weights/v054b")
SEEDS = (602, 603)


def fit_seed(sd, tr, va, cfg, initial, reference):
    start = time.monotonic()
    d = tr[0]
    _, ids, n = np.unique(np.column_stack([d["A"], d["retry"]]), axis=0,
                          return_inverse=True, return_counts=True)
    p = 1./np.sqrt(n[ids.ravel()])
    draws = np.random.default_rng(sd).choice(len(p), size=(prior.STEPS,prior.BATCH), p=p/p.sum())
    digest = hashlib.sha256(draws.tobytes()).hexdigest()
    require(digest == reference["draws"][str(sd)], "BC sampling order mismatch")
    prior.seed(sd)
    net = protocol.Model(bc=True).cuda()
    net.core.load_state_dict(initial["net"],strict=True)
    revision = {k:v.detach().clone() for k,v in net.relocalize.state_dict().items()}
    before = protocol.metrics(va[0],protocol.predict(net,va[1]))
    trace,delta = protocol.fit(net,tr,torch.as_tensor(draws,dtype=torch.long,device="cuda"))
    require(all(torch.equal(net.relocalize.state_dict()[k],v) for k,v in revision.items()),
            "target revision changed")
    raw = protocol.predict(net,va[1])
    after = protocol.metrics(va[0],raw)
    ck = dict(group="BC",version="v053",seed=sd,endpoint_only=True,supervised_step=5,
              net={k:v.detach().cpu() for k,v in net.state_dict().items()},
              actor=initial["actor"],encoder=initial["encoder"])
    return ck, dict(name=f"End_{sd}", config=dict(cfg,seed=sd,draws_sha256=digest),
                    before=before,validation=after,trace=trace,
                    seconds=time.monotonic()-start, max_endpoint_weight_change=delta), raw


def main():
    require(__debug__ and torch.cuda.device_count()==1,"require single GPU and enabled assertions")
    require(not OUT.exists() and not any((W/f"End_{sd}.pt").exists() for sd in SEEDS),
            "refusing to overwrite previous results")
    reference = prior.read("runs/v053_fit/summary.json")["config"]
    original = prior.read("runs/v054b_endpoint/summary.json")
    require(sha(W/"End_601.pt")==original["sha256"],"published 601 checkpoint changed")
    require(sha(Path(protocol.__file__))==original["config"]["source_sha256"],
            "published 601 protocol changed")
    prior.seed(601)
    tr,va,_,cfg = protocol.data()
    cfg.update(training_driver=sha(Path(__file__)), gpu=torch.cuda.get_device_name(),
               visible=os.environ["CUDA_VISIBLE_DEVICES"], torch_version=str(torch.__version__))
    initial = torch.load(protocol.INITIAL,map_location="cpu",weights_only=True)
    require(initial["group"]=="BC" and initial["seed"]==601,"unexpected shared initializer")
    metrics = {}
    ctrl = prior.restore(prior.Agent,prior.BASE/"intact").requires_grad_(False).eval().control
    for sd in SEEDS:
        ck,score,raw = fit_seed(sd,tr,va,cfg,initial,reference)
        path = W/f"End_{sd}.pt"
        with path.open("xb") as handle:
            torch.save(ck,handle)
        readback = torch.load(path,map_location="cpu",weights_only=True)
        restored = protocol.restore(ctrl,readback)
        result = protocol.predict(restored,va[1])
        np.testing.assert_allclose(result,raw,rtol=1e-6,atol=1e-6)
        require(all(torch.equal(value,module.state_dict()[k].cpu())
                    for name,module in (("actor",ctrl.actor),("encoder",ctrl.action_encoder))
                    for k,value in initial[name].items()),"compatibility payload changed")
        score.update(path=str(path),sha256=sha(path),
                     checks=dict(actor_used_in_training=False,actor_and_encoder_unchanged=True,
                                 calibration_unchanged=True,unused_decoder_rows_unchanged=True,
                                 reload_max_abs=float(np.max(np.abs(result-raw))),draw_order_matches=True))
        metrics[score["name"]]=score
        print("VERIFIED",sd,score["sha256"],score["validation"]["all"],score["checks"],flush=True)
    require(sha(W/"End_601.pt")==original["sha256"],"601 checkpoint changed")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    prior.save(OUT,dict(metrics=metrics,preserved_601_sha256=original["sha256"],
                        protocol_sha256=sha(Path(protocol.__file__)),driver_sha256=sha(Path(__file__))))


if __name__=="__main__":
    main()
