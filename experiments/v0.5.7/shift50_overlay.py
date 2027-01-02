"""Optional measured top view for the occluded part of both recordings."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np

import hl_score as h
from shift50_review import PLAN_SHA
import shift50_video as video


def track(arm,block):
    """World X/Y coordinates in mm, with the step-49 block centre at the origin."""
    center = h._center(block)*1000.
    tip = h._tcp(arm[:,7:]).astype(float)*1000.
    ref = center[48,:2]
    data = np.column_stack((center[:,:2]-ref,tip[:,:2]-ref,
                            np.linalg.norm(tip[:,:2]-center[:,:2],axis=1)))
    assert data.shape == (590,5) and np.isfinite(data).all()
    return data[44:135].round(5).tolist()


SCRIPT = """
const tracks=__TRACKS__,mapButton=byId("mapButton"),mapView=byId("mapView");
let showMap=true;
function plotMap(i){
  mapView.hidden=!showMap||i<44||i>134;
  if(mapView.hidden) return;
  const g=mapView.getContext("2d"),j=i-44;
  g.clearRect(0,0,2576,720);
  for(let side=0;side<2;side++){
    const row=tracks[side][j],u=y=>137-2.65*y,w=x=>125-2.65*x;
    g.save();g.translate(side*1296+18,18);
    g.fillStyle="rgba(9,23,40,.94)";g.beginPath();g.roundRect(0,0,424,355,20);g.fill();
    g.fillStyle="#f1f6ff";g.font="bold 28px Microsoft YaHei, sans-serif";
    g.fillText("俯视示意  ·  实测中心",24,41);
    g.lineWidth=2;g.strokeStyle="#39506a";g.setLineDash([6,6]);
    g.beginPath();g.moveTo(u(0),87);g.lineTo(u(0),282);g.moveTo(24,w(0));g.lineTo(400,w(0));g.stroke();
    g.setLineDash([]);
    g.font="25px Microsoft YaHei, sans-serif";g.fillStyle="#ff9483";g.fillText("● 红块",24,78);
    g.fillStyle="#6de5d3";g.fillText("＋ 夹爪",151,78);
    g.fillStyle="#bfccde";g.fillText("20 mm",304,78);
    g.fillRect(321,88,53,3);
    g.strokeStyle="#6de5d3";g.lineWidth=3;g.beginPath();
    for(let n=Math.max(0,j-9);n<=j;n++){
      const p=tracks[side][n];g.lineTo(u(p[3]),w(p[2]));
    }
    g.stroke();
    g.fillStyle="#ff796a";g.beginPath();g.arc(u(row[1]),w(row[0]),12,0,2*Math.PI);g.fill();
    const a=u(row[3]),b=w(row[2]);g.lineWidth=6;
    g.beginPath();g.moveTo(a-15,b);g.lineTo(a+15,b);g.moveTo(a,b-15);g.lineTo(a,b+15);g.stroke();
    g.fillStyle="#f1f6ff";g.font="bold 29px Microsoft YaHei, sans-serif";
    g.fillText("水平相距   "+row[4].toFixed(2)+" mm",24,330);g.restore();
  }
}
mapButton.onclick=()=>{
  showMap=!showMap;mapButton.setAttribute("aria-pressed",String(showMap));plotMap(index());
};
"""


def page(label,tracks):
    text = video.player(label)
    assert len(tracks) == 2 and all(len(side)==91 for side in tracks)
    hook = 'function show(i=index()){'
    assert text.count(hook)==1 and text.count('</section>')==1
    script = SCRIPT.replace("__TRACKS__",json.dumps(tracks,allow_nan=False,separators=(",",":")))
    text = text.replace(hook,script+hook+"\n  plotMap(i);")
    text = text.replace('</section>','<canvas id="mapView" width="2576" height="720" hidden '
                         'aria-label="第 45 至 135 帧，红块与右爪的实测俯视位置"></canvas></section>')
    return text.replace('<button id="zoom"', '<button id="mapButton" aria-pressed="true">'
                        '俯视示意 45–135 帧</button><button id="zoom"')


def render(base):
    qa = json.loads((base/video.QA).read_bytes())
    assert qa["plan_sha256"] == PLAN_SHA and qa["frames"] == 590
    assert sha256((base/video.PAIR).read_bytes()).hexdigest() == qa["sha256"][video.PAIR]
    tracks = []
    with ZipFile(base/video.ARCHIVE) as z:
        meta = video.metadata(z)
        assert all(qa[k]==v for k,v in meta.items())
        for v in ("C","R12"):
            root,hashes = video.source(z,v)
            cfg = json.loads(video.verified(z,root,hashes,"config.json"))
            with np.load(BytesIO(video.verified(z,root,hashes,"state.npz"))) as states:
                coords = track(states["arm"][:,0],states["objects"][:,0,cfg["objects"].index("red_brick")])
            tracks.append(coords)
    text = page(video.caption(meta),tracks)
    (base/video.PLAYER).write_text(text,encoding="utf8")
    return [side[84-45][-1] for side in tracks]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    print("Step 84 horizontal errors (mm)",render(video.h.BASE))
