"""INTACT single-task E1 core. Use unmodified upstream modules by exact digest.

Set up using python -m experiments original90.py stage <verified-author-checkout>
from a project root with the experiment PYTHONPATH. This copies five files to
an isolated directory. Never use sys.path to shadow project source.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
import shutil
from functools import lru_cache
from types import SimpleNamespace

COMMIT="69f8a2e96c00417a1df1b321e736d2e2634ebe30"
AUTHOR=Path("cache/v056/reference90")
FILES={
    "module.py":"d9ffcb0d178ae3b375c9b0f33ac48a118ae606aec3a26d734f3e9881d6870f5f",
    "jepa.py":"7811e46bac120b2fb89a89a418d7fa9ff7c1f8efcee35092bfcb088ce5e60652",
    "train.py":"794a59bf42d5d6f6a70b8b894cb4005ffae483ff9bb82be88d34fa5ffd8bb3f5",
    "intact.yaml":"9a08fe203e7c3d74261c4cdc97b64ca9313f9e25c38092b46ac901df1dc096e2",
    "LICENSE":"18050da872ba66b9323605ed190258b991f6ee4e523c1018d654df5276e71ef4",
}


def check90():
    for f,h in FILES.items():
        p=AUTHOR/f
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError("Upstream file mismatch: "+f)


def stage90(path):
    source=Path(path)
    AUTHOR.mkdir(exist_ok=False,parents=True)
    for f in FILES:
        p=source/("config/train/model" if f.endswith(".yaml") else "")/f
        shutil.copyfile(p,AUTHOR/f)
    check90()


@lru_cache(None)
def modules90():
    check90()
    def load(stem):
        spec=importlib.util.spec_from_file_location("intact90_"+stem,AUTHOR/(stem+".py"))
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return load("module"),load("jepa")


def reference90():
    """Use only the three pinned, pure training functions for equivalence tests."""
    import torch
    check90()
    api={"predict_adjacent_latents","construct_intents","paired_intent_action_loss"}
    tree=ast.parse((AUTHOR/"train.py").read_text(encoding="utf8"))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in api]
    g={"torch":torch}
    exec(compile(tree,"INTACT@"+COMMIT,"exec"),g)
    return SimpleNamespace(**{k:g[k] for k in api})


def build90(dim=10,vision=True):
    from torch import nn
    lib,jepa=modules90()
    if vision:
        from transformers import ViTModel,ViTConfig
        # stable-pretraining 0.1.7 vit_hf(tiny,14,224,False,False)
        cfg=ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,
                      intermediate_size=768,image_size=224,patch_size=14)
        encoder=ViTModel(cfg,add_pooling_layer=False,use_mask_token=False)
    else:
        encoder=nn.Identity()
    def projection():
        return lib.MLP(192,2048,192,norm_fn=nn.BatchNorm1d)
    m=jepa.JEPA(encoder=encoder,
        predictor=lib.ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,
                depth=6,heads=16,dim_head=64,mlp_dim=2048,dropout=.1,emb_dropout=0.),
        action_encoder=lib.Embedder(input_dim=dim,emb_dim=192),
        intent_actor=lib.IntentActionActor(embed_dim=192,action_emb_dim=192,action_dim=dim,
                   hidden_dim=1024,depth=3,dropout=0.,min_log_std=-5.,max_log_std=2.),
        projector=projection(),pred_proj=projection())
    m.sigreg=lib.SIGReg(knots=17,num_proj=1024)
    return m


def forward90(m,z,emb,N=3):
    """Keep the upstream BN call boundaries including discarded prefix outputs."""
    import torch
    assert z.shape[1:]==(8,192) and emb.shape[1:]==(7,192)
    if N==1:
        return m.predict(z[:,:7].reshape(-1,1,192),emb.reshape(-1,1,192)).reshape(-1,7,192)
    assert N==3
    def windows(x):
        return torch.cat([x[:,i:i+3] for i in range(1,5)],dim=0)
    warm=m.predict(z[:,:3],emb[:,:3])
    tail=m.predict(windows(z),windows(emb))[:,-1].reshape(4,len(z),192)
    return torch.cat((warm,tail.transpose(0,1)),1)


def intents90(z):
    return z[:,1:]-z[:,:7],z[:,7:].detach()-z[:,:7]


def objective90(m,z,actions,prev):
    import torch
    assert z.shape[1:]==(8,192) and actions.shape==prev.shape==(len(z),7,m.get_action_dim())
    pred=forward90(m,z,m.action_encoder(actions))
    forward=(pred-z[:,1:]).square().mean()
    sig=m.sigreg(z.transpose(0,1))
    local,goal=intents90(z)
    def dup(x):
        return x.reshape(-1,1,x.shape[-1]).repeat(2,1,1)
    nll=m.action_nll(dup(z[:,:7]),torch.cat((local,goal)).reshape(-1,1,192),
         dup(prev),dup(actions),reduction="none")["nll"]
    l,g=[x.mean() for x in nll.chunk(2)]
    return forward+.02*sig+.1*l+.05*g,dict(forward=forward,sigreg=sig,local=l,goal=g)


def direct90(m,start,goal,prev,mode="normal"):
    import torch
    assert mode in ("normal","copy","permute")
    assert start.shape==goal.shape==(len(prev),192) and prev.shape==(len(start),m.get_action_dim())
    xs,commands=[start],[]
    for step in range(5):
        z=xs[-1]
        action=m.intent_actor.action_mean(z,goal-z,m.action_encoder(prev[:,None])[:,0])
        commands.append(action)
        znext=m.predict(torch.stack(xs[-3:],1),m.action_encoder(torch.stack(commands[-3:],1)))[:,-1]
        if mode=="permute":
            znext=znext.roll(1,0)
        xs.append(z if mode=="copy" else znext)
        prev=action
    return torch.stack(commands,1),torch.stack(xs[1:],1)


def advance90(executed,actual,mean,std):
    """Advance the primitive clock only with executed commands, including partial blocks."""
    import torch
    assert executed.shape[-2]==5 and actual.shape[-2]>0
    return (torch.cat([executed,actual],-2)[...,-5:,:]-mean)/std


if __name__=="__main__":
    assert sys.argv[1]=="stage"
    stage90(sys.argv[2])
