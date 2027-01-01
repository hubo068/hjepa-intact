"""Reread already accepted sixth-round physical outcomes. No new rollouts."""
from statistics import median
from review114 import result, PAIR
from stats114 import verify,MAIN,SEEDS,TESTS
from publish88 import table


def grasp(rows,objects,groups,n):
    out=[]
    for g in groups:
        episodes=[r for r in rows if r["group"]==g]
        assert len(episodes)==n
        for color,label in zip(("red","yellow","green"),("红","黄","绿")):
            blocks=[o for o in objects if o["group"]==g and o["color"]==color]
            assert len(blocks)==n and len({(o["seed"],o["training"]) for o in blocks})==n
            valid=[o for o in blocks if o["target"] and o["crossing"] is not None]
            def mid(v,k):
                return f"{median([r[k] for r in v]):.2f}" if v else "—"
            empty=[o for o in valid if o["empty"]]
            moved=[o for o in valid if o["event"]]
            items=[r["pieces"][color] for r in episodes]
            out.append([g,label,len(valid),mid(valid,"miss"),len(empty),mid(empty,"vertical"),
                        len(moved),mid(moved,"vertical"),sum(r["event"] and not r["passed"] for r in items),
                        sum(r["slip"] for r in items)])
    return table(["模型","块","有效","水平 mm","抓空","抓空 Z","搬运","搬运 Z","搬后未放稳","闭爪滑落"],out)


def prior():
    d=result(PAIR)
    b=d["records"]
    verify(b,d["statistics"],d["statistics"]["seeds"],MAIN,SEEDS,TESTS)
    return grasp([r for x in b for r in x["rows"]],[o for x in b for o in x["objects"]],
                 ("T12","R12","D12","D0"),40)


if __name__=="__main__":print(prior())
