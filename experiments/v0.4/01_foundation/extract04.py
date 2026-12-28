"""Causal, sparse multi-view signal extraction for the fixed training and validation split."""
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import os, hashlib
import av, cv2
import numpy as np

from audit import arrays,paths,OUT,ROOT,load,save
from scene04 import detect,wrist,draw,COLORS
from phase04 import PhaseTracker, STAGES

# Annotations made before viewing detections on this panel, pixel units at 480 x 270.
# [red cube, yellow cube, green cube, red sheet, yellow sheet, green sheet].
# The red cube at the far left of 340 is almost completely occluded, left unlabelled.
ANCHORS = {
 1:[[249,229],[247,173],[370,222],[333,117],[143,117],[236,116]],
 17:[[239,179],[103,214],[363,177],[340,116],[245,115],[148,112]],
 58:[[108,219],[234,227],[125,175],[334,117],[141,114],[239,114]],
 73:[[223,215],[107,218],[246,215],[153,111],[342,114],[246,110]],
 112:[[237,170],[347,164],[247,229],[350,110],[247,106],[152,107]],
 122:[[223,215],[378,224],[254,215],[152,114],[343,117],[245,114]],
 141:[[360,226],[146,166],[245,175],[260,105],[351,106],[164,104]],
 146:[[365,223],[358,176],[118,210],[268,103],[363,105],[178,104]],
 247:[[361,226],[158,168],[273,173],[362,104],[267,103],[178,104]],
 265:[[249,179],[119,177],[97,222],[340,122],[246,120],[155,121]],
 302:[[237,227],[368,221],[243,178],[344,118],[246,122],[159,121]],
 340:[None,[351,214],[87,218],[136,94],[305,98],[219,95]],
}
SPLIT_HASH="edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3"
def partitions():
    assert hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest()==SPLIT_HASH
    split=load(OUT/"split.json")["partitions"]
    assert len(set(split["train"]+split["val"]))==406
    assert not set(split["train"]+split["val"]).intersection(split["test"])
    return {key:split[key] for key in ("train","val")}


def extract(args):
    folder,ep=args
    cv2.setNumThreads(1)
    s,_,times=arrays(ep)
    tracker=PhaseTracker()
    ticks=np.arange(0,len(s),5)
    rows=[]
    ts=[]
    reviews=[]
    with ExitStack() as stack:
        vids=[stack.enter_context(av.open(str(p))) for p in paths(ep)[1]]
        for vid in vids:
            vid.streams.video[0].thread_count=1
        streams=[v.decode(video=0) for v in vids]
        for t in range(len(s)):
            views=[next(v) for v in streams]
            if t%5: continue
            assert max(abs(f.time-times[t]) for f in views)<.025
            front,left,right=[f.to_ndarray(format="rgb24") for f in views]
            scene=detect(front)
            wr=np.stack([wrist(left),wrist(right)])
            phase=tracker.step(s[t,:14],scene,wr)
            rows.append(np.concatenate([scene.ravel(),wr.ravel(),phase]))
            if ep in ANCHORS and t==0:
                panel=cv2.resize(draw(front,scene),(640,360),interpolation=cv2.INTER_AREA)
                cv2.putText(panel,str(ep),(8,26),0,.85,(255,255,255),2)
                cv2.imwrite(str(folder/f"det_{ep:03}.jpg"),panel[:,:,::-1])
            if ep in list(ANCHORS)[:6] and t<330:
                # Blind follow-up panels show frames around first closure regardless of detector outputs.
                if max(s[t,6],s[t,13])>=.72 and not ts:
                    ts=[t,t+15,t+35,t+60,t+90,t+120]
                if t in ts:
                    panel=np.hstack([cv2.resize(x,(212,145)) for x in (front,left,right)])
                    cv2.putText(panel,f"{ep}/{t}",(4,22),0,.57,(255,255,255),2)
                    reviews.append(panel)
    if reviews:
        cv2.imwrite(str(folder/f"blind_{ep:03}.jpg"),np.vstack(reviews)[:,:,::-1])
    x=np.array(rows,dtype=np.float32)
    assert x.shape==(len(ticks),40) and np.isfinite(x).all()
    np.save(folder/f"{ep:03}.npy",x,allow_pickle=False)
    return ep,tracker.events


def summarize(folder,ids,all_events):
    mats=np.vstack([np.load(folder/f"{ep:03}.npy") for ep in ids])
    stage=mats[:,24:31]
    start=np.stack([np.load(folder/f"{ep:03}.npy")[0,:18].reshape(3,2,3) for ep in ids])
    events=[e for ep in ids for e in all_events[ep]]
    releases=[e for e in events if e["event"]=="release"]
    return dict(episodes=len(ids),ticks=len(mats),initial_6_visible=int(((start[...,2]>=.5).all((1,2))).sum()),
          initial_visibility=(start[...,2]>=.5).sum(0).tolist(),
          stages=dict(zip(STAGES,stage.sum(0).astype(int).tolist())),unknown=int((stage.sum(1)==0).sum()),
          events=Counter(e["event"] for e in events),with_lift=sum(e["lifted"] for e in releases),
          with_follow=sum(e["follow"] for e in releases),follow_colors=Counter(e["color"] for e in releases if e["follow"]),
          ambiguous=int(mats[:,-1].sum()))


def main():
    folder=ROOT/"runs"/os.environ["RUN"]
    folder.mkdir()
    split=partitions()
    assert set(ANCHORS)<=set(split["val"])
    events={}
    with ProcessPoolExecutor(12) as ex:
        for ep,records in ex.map(extract,[(folder,i) for i in split["train"]+split["val"]]):
            events[ep]=records
            if len(events)%20==0: print("indexed",len(events),flush=True)
    save(folder/"events.json",events)
    checks=[]
    for ep,labels in ANCHORS.items():
        pred=np.load(folder/f"{ep:03}.npy")[0,:18].reshape(3,2,3).transpose(1,0,2).reshape(-1,3)
        for i,(xy,p) in enumerate(zip(labels,pred)):
            if xy is None: continue
            dist=float(np.linalg.norm(p[:2]*[480,270]-xy))
            checks.append(dict(ep=ep,kind="block" if i<3 else "paper",color=COLORS[i%3],distance=dist,
                       score=float(p[2]),hit=bool(p[2]>=.5 and dist<=(12 if i<3 else 22))))
    save(folder/"anchor_checks.json",checks)
    results={k:summarize(folder,v,events) for k,v in split.items()}
    for k in ("block","paper"):
        selected=[x for x in checks if x["kind"]==k]
        results[k]=dict(hit=sum(x["hit"] for x in selected),total=len(selected),
                        median_px=float(np.median([x["distance"] for x in selected])))
    results["split_sha256"]=SPLIT_HASH
    save(folder/"index04.json",results)
    print(results)


if __name__=="__main__":
    main()
