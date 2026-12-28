"""A previous attempt stopped before the first motion. Preserve its records."""
from lane51 import make_bound
def jobs_for(stage,tag):
    if stage=='resume':
        return [dict(j,name=tag+'_'+j['method']) for j in make_bound() if j['method']!='old']
    raise ValueError(stage)
