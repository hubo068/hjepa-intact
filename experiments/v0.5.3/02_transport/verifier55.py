"""V0.5.3b closed-loop verifier. Sensor inputs only. Inference needs NumPy.
The first 13 values of a frame keep the previous verifier's input interface.
"""
from pathlib import Path
import numpy as np
import verifier54 as old

CLASSES = old.CLASSES
WEIGHTS = Path('weights/v53b/verifier.json')
OUT = Path('runs/v53b_verifier')
BASE = old.BASE + ('dark_near','dark_dist','dark_fill','dark_x','dark_y',
                   'dark_wrist','dark_wrist_x','dark_wrist_y','dark_wrist_sd',
                   'pad_center','pad_left','pad_right','edge','pad_near',
                   'tip_x','tip_y')
# Hand XY is used only for differences; absolute layout cannot be a predictor.
DYNAMIC = BASE[:-2]
NAMES = [key+'_'+t for t in ('now','peak','lastdiff','span') for key in DYNAMIC]
NAMES += ['jaw_min','jaw_reopened','height_gain','height_loss','xy_move',
          'motion_front','motion_wrist','max_jump_wrist','pad_retained',
          'gap_gain','wrist_fill_change','wrist_gain','height_max']

def _block(im,color):
    # Brick colours are darker than the papers. Complements, not replaces,
    # the previous light-invariant mask in the presence of shading.
    r,g,b=np.moveaxis(im.astype(np.int32),2,0)
    if color==0:
        return (r>36)&(r<160)&(10*r>13*g+50)&(10*r>12*b+50)
    return (g>36)&(g<170)&(10*g>12*r+35)&(10*g>13*b+50)

def frame(state,det,front_rgb,wrist_rgb,c):
    """HWC RGB uint8. Returns an observation with no pose or action labels."""
    raw=old.frame(state,det,front_rgb,wrist_rgb,c)
    tip=old._tcp(state)
    x,y,z=tip-[-.23765,-.25918,.287]
    f=686.209386/max(.1,.57357379*x-.8191539*z)
    u,v=640-f*y,360-f*(.8191539*x+.57357379*z)
    h,w=front_rgb.shape[:2]
    axis=np.linspace(-.105,.105,71)
    ix=np.rint((u+f*axis)*w/1280).astype(int)
    iy=np.rint((v+f*axis)*h/720).astype(int)
    patch=front_rgb[np.clip(iy,0,h-1)[:,None],np.clip(ix,0,w-1)]
    patch[(iy[:,None]<0)|(iy[:,None]>=h)|(ix<0)|(ix>=w)]=0
    a=_block(patch,c)
    i,j=np.nonzero(a)
    dx,dy=(j-35)*3,(i-35)*3
    dist=float(np.hypot(dx,dy).min()) if len(i) else 150.
    fx,fy=(dx.mean(),dy.mean()) if len(i) else (0.,0.)
    h,w=wrist_rgb.shape[:2]
    wrist=wrist_rgb[(np.arange(60)*h//60)[:,None],np.arange(80)*w//80]
    m=_block(wrist,c)
    i,j=np.nonzero(m)
    wx,wy,sd=(j.mean()-40,i.mean()-30,np.hypot(j.std(),i.std())) if len(i) else (0.,0.,0.)
    return np.r_[raw,a[24:47,24:47].mean(),dist,a.mean(),fx,fy,
                 m.mean(),wx,wy,sd,m[45:,30:50].mean(),m[45:,15:30].mean(),
                 m[45:,50:65].mean(),m[-3:,25:55].mean(),m[34:48,28:52].mean(),
                 tip[:2]*1000.]

def features(frames):
    """Four sensor snapshots at 0.5 s intervals, ending at the decision."""
    if len(frames)<10:
        raise ValueError('Need 10 packets including the decision observation')
    a=np.asarray([frames[i] for i in (-10,-7,-4,-1)],float)
    if a.shape!=(4,len(BASE)) or not np.isfinite(a).all():
        raise ValueError('Malformed observation sequence')
    x=a[:,:-2]
    def moves(k):
        return np.linalg.norm(np.diff(a[:,k:k+2],axis=0),axis=1)
    return np.r_[x[-1],x[:-1].max(0),x[-1]-x[-2],np.ptp(x,axis=0),
                 a[:,1].min(),a[-1,1]-a[:,1].min(),a[-1,0]-a[0,0],a[:,0].max()-a[-1,0],
                 moves(27).sum(),moves(16).sum(),moves(19).sum(),moves(19).max(),
                 a[1:,22].min(),a[-1,14]-a[:,14].min(),a[-1,18]-a[0,18],
                 a[-1,22]-a[0,22],a[:,0].max()]

def probabilities(model,xx):
    """Portable forest format. Same split values and float32 comparisons as on CPU."""
    if model['features']!=NAMES or model['classes']!=list(CLASSES):
        raise ValueError('Wrong verifier schema')
    x=np.atleast_2d(np.asarray(xx,np.float32))
    if x.shape[1]!=len(NAMES) or not np.isfinite(x).all():
        raise ValueError('Malformed feature input')
    p=np.zeros((len(x),4),float)
    if len(x)==1:
        for t in model['trees']:
            k=0
            while t[k][0]>=0:
                col,threshold,left,right=t[k]
                k=left if float(x[0,col])<=threshold else right
            p[0]+=t[k][1:]
    else:
        for t in model['trees']:
            def walk(k,idx):
                if len(idx)==0:return
                if t[k][0]<0:
                    p[idx]+=t[k][1:]
                    return
                col,threshold,left,right=t[k]
                le=x[idx,col].astype(float)<=threshold
                walk(left,idx[le])
                walk(right,idx[~le])
            walk(0,np.arange(len(x)))
    return p/len(model['trees'])

def predict(model,frames):
    """Uncalibrated class scores. No image history shared across environments."""
    return dict(zip(CLASSES,map(float,probabilities(model,features(frames))[0])))
