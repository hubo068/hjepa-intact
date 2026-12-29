"""Post-hoc verification only. No manual annotations are given to the detectors."""
from replay57_fruit import TASK,detect
from replay57 import TASKS,OUT,load,split,data,files,save
from replay57_extract import columns,digest
from collections import Counter
import csv
import cv2
import numpy as np
cv2.setNumThreads(1)

# Frames reviewed separately using the jaw-and-motion candidates before joining
# any fruit predictions. Codes are in order of jaw reopening.
ANNOTATED={7:'bap',8:'abp',10:'apb',14:'apb',28:'pba',29:'pab',36:'b-ap',39:'bpa',41:'pab',43:'abp'}
NAME={'b':'banana','a':'apple','p':'pear','-':'unknown'}

def still(task,i,k,q):
    assert i in split()[task]['val']
    cap=cv2.VideoCapture(str(files(task,i)[k]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,q)
    ok,img=cap.read();cap.release()
    assert ok
    return img

def sheet(task,rows,filename):
    canvas=np.full((66+165*len(rows),1090,3),242,np.uint8)
    canvas[:56]=[66,49,29]
    def text(x,y,s,color=(62,48,28),scale=.52):
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    title=('Fruit: wrist at mid-transfer and final basket' if task==TASK
            else 'Buttons: first crossing of each colour (fused detector)')
    text(20,35,title+'    |    validation only',(249,244,237),.73)
    for n,(i,ev) in enumerate(rows):
        y=65+165*n
        text(7,y+45,f'ID {i:02}')
        for j,(v,q,caption) in enumerate(ev):
            x=82+j*200
            img=still(task,i,v,q)
            canvas[y:y+132,x:x+192]=cv2.resize(img,(192,132),interpolation=cv2.INTER_AREA)
            text(x,y+153,caption,scale=.46)
        if task==TASK:
            _,_,t=data(task,i)
            img=still(task,i,1,len(t)-1)[75:260,100:460]
            canvas[y:y+101,883:1080]=cv2.resize(img,(197,101),interpolation=cv2.INTER_AREA)
            text(891,y+124,'Last front image')
    assert cv2.imwrite(str(OUT/filename),canvas,[int(cv2.IMWRITE_JPEG_QUALITY),87])

def main():
    assert sorted(ANNOTATED)==split()[TASK]['val']
    with (OUT/'fruit_events.csv').open() as f:
        tracked=[r for r in csv.DictReader(f) if r['part']=='val' and r['transport']=='True']
    examples=[]
    reviewed=[]
    for i,codes in ANNOTATED.items():
        motion=[r for r in detect(data(TASK,i)[0]) if r['transport']]
        found=[r for r in tracked if int(r['episode'])==i]
        assert len(codes)==len(motion)==len(found)
        row=[]
        for code,r,z in zip(codes,motion,found):
            assert r['close']==int(z['close']) and r['release']==int(z['release'])
            q=(r['close']+r['release'])//2
            ref=NAME[code]
            row.append((r['arm']+2,q,f'{q}   {ref}'))
            reviewed.append(dict(episode=i,arm=r['arm'],frame=q,reference=ref,
                assigned=z['label'],at_contact=z['single'],match=ref==z['label'],
                contact_match=ref==z['single']))
        examples.append((i,row))
    sheet(TASK,examples,'fruit_review.jpg')
    columns(reviewed,OUT/'fruit_review.csv')
    button=load(OUT/'button_predictions.json')['rows']
    examples=[]
    for r in button:
        if r['part']!='val' or r['method']!='fused':continue
        images=[(e['arm']+2,e['frame'],f"{e['frame']}   {e['color']}") for e in r['events'] if e['new']]
        examples.append((r['episode'],images))
    sheet(TASKS[1],examples,'button_review.jpg')
    report={}
    for subset,x in [('all',reviewed),('visible',[r for r in reviewed if r['reference']!='unknown'])]:
        report[subset]=dict(n=len(x),single=sum(r['contact_match'] for r in x),
            median=sum(r['match'] for r in x),manual=Counter(r['reference'] for r in x))
    save(OUT/'review.json',report)
    print(report)
if __name__=='__main__':main()
