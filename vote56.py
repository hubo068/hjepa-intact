"""Make decisions before the first branch runs. No labels or intervention metadata."""
import json,hashlib
import value56 as V
import recovery55 as R
SEEDS=(601,602,603)

class Selector:
    def __init__(self,root):
        def load(p):return json.loads((root/p).read_text())
        summ=load('runs/v53d_fit/summary.json')
        self.prior=summ['empirical']['train_means']
        self.head={}
        self.old={}
        for sd in SEEDS:
            self.old[sd]=load(f'weights/v53b/Joint_{sd}.json')
            for g in V.GROUPS:
                k=f'{g}_{sd}'
                path=f'weights/v53d/{k}.json'
                if hashlib.sha256((root/path).read_bytes()).hexdigest()!=summ['metrics'][k]['sha256']:
                    raise ValueError('weight mismatch '+k)
                self.head[g,sd]=load(path)
    def __call__(self,first,h,A):
        assert set(first)=={'start','end','prob','pred','frames'}
        kind=first['pred']
        assert kind==max(first['prob'],key=first['prob'].get)
        verified=kind=='held'
        votes={}
        def add(g,sd,action,p=None):
            if g!='Legacy':action='accept' if verified else action
            assert g=='Legacy' or (action=='accept')==verified
            votes.setdefault(g,[]).append(dict(sd=sd,action=action,pred=p))
        add('Fixed',601,'relocate')
        add('Class',601,dict(held='accept',descent='lift',miss='relocate',slip='search')[kind])
        prior={k:dict(**v,utility=V.utility(v['p'],V.steps(k,A),v['mm'])) for k,v in self.prior.items()}
        add('Prior',601,V.choose(prior),prior)
        for sd in SEEDS:
            scores=R.predict(self.old[sd],first['prob'],first['frames'],h)
            add('Legacy',sd,max(scores,key=scores.get))
            add('Veto',sd,max(V.ACTIONS,key=scores.get))
            for g in V.GROUPS:
                m=self.head[g,sd]
                p=V.predict(m,first,None if g=='Obs' else h,A)
                add(g,sd,V.choose(p),p)
                if g=='INTACT':
                    add('NoCost',sd,max(V.ACTIONS,key=lambda k:p[k]['p']),p)
                    mean=V.predict(m,first,m['center'],A)
                    add('MeanHidden',sd,V.choose(mean),mean)
        return votes
