"""Wandelt BiSeNetM (CoinCheung/BiSeNet, MIT, COCO-Stuff) in ein ONNX mit nur einem Ausgang "Himmel" um.

Benoetigt das geklonte Projekt und model_final_m_coco.pth; Pfade unten anpassen."""
import sys,torch,torch.nn as nn; sys.path.insert(0,'/tmp/real/b')
import torch.nn.functional as F
from lib.models import model_factory
def sdpa(q,k,v,*a,scale=None,**kw):
    d=float(int(q.shape[-1])); return torch.softmax(q@k.transpose(-2,-1)*(d**-.5 if scale is None else scale),-1)@v
F.scaled_dot_product_attention=sdpa
def r6(x,inplace=False): return F.relu(x)-F.relu(x-6)
F.relu6=r6
class R6(nn.Module):
    def forward(s,x): return r6(x)
missing=[11,25,28,29,44,65,67,68,70,82,90]; remain=[i for i in range(182) if i not in missing]
SKY=[remain.index(156),remain.index(105)]
import lib.models.bisenetm as BM
def einfach(s,x):  # nur zweidimensionale Matrizen: verstehen auch alte OpenCV-Fassungen
    _,C,H,Wd=[int(v) for v in x.shape]; h=s.head_chan; q=s.conv_q(x); kv=s.conv_kv(s.conv_sr(x)); o=[]
    for i in range(s.n_heads):
        a=q[:,i*h:(i+1)*h].reshape(h,H*Wd).transpose(0,1); k=kv[:,i*h:(i+1)*h].reshape(h,-1); v=kv[:,C+i*h:C+(i+1)*h].reshape(h,-1)
        w=torch.softmax(torch.matmul(a,k),1); o.append(torch.matmul(w,v.transpose(0,1)).transpose(0,1).reshape(1,h,H,Wd))
    return s.conv_proj(torch.cat(o,1))
BM.SRQKVAttention.forward=einfach
class W(nn.Module):
    def __init__(s,t,p):
        super().__init__(); s.n=model_factory[t](171,aux_mode='eval'); r=s.n.load_state_dict(torch.load(p,map_location='cpu'),strict=False); print(t,'fehlt',len(r.missing_keys),r.missing_keys[:3]); s.n.eval()
        if hasattr(s.n,'deploy'): s.n.deploy()
        for m in s.n.modules():
            if isinstance(m,BM.SRQKVAttention):
                with torch.no_grad(): m.conv_q.weight.mul_(m.head_chan**-.5); m.conv_q.bias.mul_(m.head_chan**-.5)
            for k,c in list(m.named_children()):
                if isinstance(c,(nn.ReLU6,nn.Hardtanh)): setattr(m,k,R6())
    def forward(s,x):
        y=s.n(x); y=y[0] if isinstance(y,(tuple,list)) else y
        y=F.softmax(y,1); return y[:,SKY[0]:SKY[0]+1]+y[:,SKY[1]:SKY[1]+1]
for t,p in (('bisenetm','m'),):
    try:
        w=W(t,f'/tmp/real/coco_{p}.pth'); x=torch.randn(1,3,512,512)
        with torch.no_grad(): a=w(x)
        torch.onnx.export(w,x,f'/tmp/real/coco_{p}.onnx',opset_version=11,dynamo=False,input_names=['x'],output_names=['sky'],do_constant_folding=True)
        import cv2,numpy as np; n=cv2.dnn.readNetFromONNX(f'/tmp/real/coco_{p}.onnx'); n.setInput(x.numpy()); b=n.forward(); print(p,'cv2',np.abs(b-a.numpy()).max())
    except Exception as e: print(p,type(e).__name__,str(e)[:300])
