"""Image-level training, Grad-CAM pseudo-masks, held-out pixel evaluation."""
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VOC = 'aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
COLORS = [(220,50,45),(45,200,70),(55,100,230)]

def synthetic(root, seed=42):
    rng = random.Random(seed)
    for split,n in [('train',120),('val',40)]:
        for folder in ['images','masks','labels']:
            (root/split/folder).mkdir(parents=True,exist_ok=True)
        for i in range(n):
            im=Image.new('RGB',(96,96),(25,25,25)); mask=Image.new('L',im.size,0)
            d,m=ImageDraw.Draw(im),ImageDraw.Draw(mask)
            labels=rng.sample(range(3),rng.randint(1,3))
            for k,slot in zip(labels,rng.sample(range(4),len(labels))):
                x=slot%2*48+rng.randint(3,10); y=slot//2*48+rng.randint(3,10); s=rng.randint(24,35); b=(x,y,x+s,y+s)
                if k==1: d.ellipse(b,fill=COLORS[k]); m.ellipse(b,fill=k+1)
                elif k==2:
                    p=[(x+s//2,y),(x,y+s),(x+s,y+s)]; d.polygon(p,fill=COLORS[k]); m.polygon(p,fill=k+1)
                else: d.rectangle(b,fill=COLORS[k]); m.rectangle(b,fill=k+1)
            stem=f'{i:04d}'; im.save(root/split/'images'/f'{stem}.png'); mask.save(root/split/'masks'/f'{stem}.png'); (root/split/'labels'/f'{stem}.json').write_text(json.dumps(labels))

class Images(Dataset):
    def __init__(self,root,split,kind,size):
        self.root,self.split,self.kind,self.size=root,split,kind,size
        self.classes=VOC if kind=='voc' else ['rectangle','circle','triangle']
        self.tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        if kind=='voc':
            self.ids=(root/'ImageSets'/'Segmentation'/f'{split}.txt').read_text().split()
        else: self.ids=sorted(p.stem for p in (root/split/'images').glob('*.png'))
    def __len__(self): return len(self.ids)
    def __getitem__(self,i):
        import xml.etree.ElementTree as ET
        s=self.ids[i]; r=self.root
        if self.kind=='voc':
            im=Image.open(r/'JPEGImages'/f'{s}.jpg').convert('RGB')
            labels={self.classes.index(o.findtext('name')) for o in ET.parse(r/'Annotations'/f'{s}.xml').findall('object') if o.findtext('name') in self.classes}
            maskpath=r/'SegmentationClass'/f'{s}.png'
        else:
            im=Image.open(r/self.split/'images'/f'{s}.png').convert('RGB'); labels=json.loads((r/self.split/'labels'/f'{s}.json').read_text()); maskpath=r/self.split/'masks'/f'{s}.png'
        y=torch.zeros(len(self.classes)); y[list(labels)]=1
        # Training never reads pixel annotations.
        if self.split=='train': mask=torch.zeros((self.size,self.size),dtype=torch.long)
        else:
            with Image.open(maskpath) as mm: mask=torch.from_numpy(np.array(mm.resize((self.size,self.size),Image.Resampling.NEAREST),dtype=np.int64))
        return self.tf(im),y,mask,s

def make_model(n,pretrained=False):
    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc=nn.Linear(model.fc.in_features,n)
    return model

def gradcam(model,x,indices):
    maps=[]; activation=[]
    hook=model.layer4.register_forward_hook(lambda m,i,o: activation.append(o))
    try:
        logits=model(x); a=activation[0]
        for k in indices:
            g=torch.autograd.grad(logits[0,k],a,retain_graph=True)[0]
            cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
            cam=nn.functional.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0]
            cam=cam/(cam.max().clamp_min(1e-8)); maps.append(cam.detach().cpu().numpy())
    finally: hook.remove()
    return maps

def pseudo_mask(maps,indices,shape,threshold):
    if not len(indices): return np.zeros(shape,dtype=np.int64)
    arr=np.stack(maps); winner=arr.argmax(0); scores=arr.max(0)
    return np.where(scores>=threshold,np.asarray(indices)[winner]+1,0)

def confusion(pred,true,n):
    valid=(true>=0)&(true<n)
    return np.bincount(n*true[valid]+pred[valid],minlength=n*n).reshape(n,n)

def metrics(cm):
    union=cm.sum(0)+cm.sum(1)-cm.diagonal(); return np.divide(cm.diagonal(),union,out=np.full(len(cm),np.nan),where=union!=0)

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(args.threads)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.kind=='synthetic': synthetic(args.root,args.seed)
    train=Images(args.root,'train',args.kind,args.size); val=Images(args.root,'val',args.kind,args.size); n=len(train.classes)
    model=make_model(n,args.pretrained).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); lossfn=nn.BCEWithLogitsLoss(); history=[]
    for e in range(args.epochs):
        model.train(); losses=[]
        for x,y,_,_ in DataLoader(train,batch_size=args.batch,shuffle=True):
            opt.zero_grad(); loss=lossfn(model(x.to(device)),y.to(device)); loss.backward(); opt.step(); losses.append(loss.item())
        history.append(float(np.mean(losses))); print(f'Epoch {e+1}: loss={history[-1]:.4f}',flush=True)
    args.out.mkdir(parents=True,exist_ok=True); model.eval(); ys=[]; ps=[]; cm=np.zeros((n+1,n+1),dtype=np.int64); rows=[]
    for x,y,m,s in DataLoader(val,batch_size=1):
        x=x.to(device)
        with torch.no_grad(): p=model(x).sigmoid()[0].cpu().numpy()
        ys.append(y[0].numpy()); ps.append(p); idx=np.flatnonzero(p>=args.class_threshold).tolist(); maps=gradcam(model,x,idx); pred=pseudo_mask(maps,idx,m.shape[-2:],args.cam_threshold); truth=m[0].numpy(); cm+=confusion(pred,truth,n+1)
        rows.append({'image':s[0],'predicted_labels':';'.join(train.classes[k] for k in idx)})
        if len(rows)<=6:
            img=x[0].detach().cpu().permute(1,2,0).numpy()*[.229,.224,.225]+[.485,.456,.406]
            fig,ax=plt.subplots(1,3,figsize=(8,3)); ax[0].imshow(np.clip(img,0,1)); ax[1].imshow(pred,vmin=0,vmax=n,cmap='tab20'); ax[2].imshow(np.where(truth==255,0,truth),vmin=0,vmax=n,cmap='tab20')
            for a,t in zip(ax,['Input','Predicted pseudo-mask','Reference mask']): a.set_title(t); a.axis('off')
            fig.tight_layout(); fig.savefig(args.out/f'example_{len(rows)}.png'); plt.close(fig)
    y,p=np.array(ys),np.array(ps); ap=[average_precision_score(y[:,k],p[:,k]) for k in range(n) if y[:,k].sum()>0]; iou=metrics(cm)
    report={'dataset':args.kind,'train_images':len(train),'validation_images':len(val),'epochs':args.epochs,'pretrained':args.pretrained,'seed':args.seed,'image_size':args.size,'classification_threshold':args.class_threshold,'cam_threshold':args.cam_threshold,'classification_mAP':float(np.mean(ap)),'macro_F1':float(f1_score(y,p>=args.class_threshold,average='macro',zero_division=0)),'foreground_mIoU':float(np.nanmean(iou[1:])),'background_IoU':float(iou[0]),'per_class_IoU':{k:float(v) if np.isfinite(v) else None for k,v in zip(['background']+train.classes,iou)},'training_loss':history}
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)); torch.save({'state_dict':model.state_dict(),'classes':train.classes},args.out/'model.pt')
    with (args.out/'predictions.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--kind',choices=['synthetic','voc'],default='synthetic'); p.add_argument('--root',type=Path,default=Path('data/synthetic')); p.add_argument('--out',type=Path,default=Path('results/demo')); p.add_argument('--epochs',type=int,default=4); p.add_argument('--size',type=int,default=96); p.add_argument('--batch',type=int,default=16); p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2); p.add_argument('--pretrained',action='store_true'); p.add_argument('--class-threshold',type=float,default=.5); p.add_argument('--cam-threshold',type=float,default=.35); run(p.parse_args())
