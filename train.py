import numpy as np, json
d=np.load('data.npz');rng=np.random.default_rng(1)
def mlp_init(sizes):
    return [(rng.normal(0,np.sqrt(2/a),(a,b)),np.zeros(b)) for a,b in zip(sizes[:-1],sizes[1:])]
def fwd(P,X,soft=False):
    A=[X]
    for i,(W,b) in enumerate(P):
        Z=A[-1]@W+b
        if i<len(P)-1: Z=np.maximum(Z,0)
        A.append(Z)
    return A
def train(P,X,Y,loss,epochs,lr=3e-3,bs=256):
    m=[(np.zeros_like(W),np.zeros_like(b)) for W,b in P];v=[(np.zeros_like(W),np.zeros_like(b)) for W,b in P];t=0
    for ep in range(epochs):
        idx=rng.permutation(len(X))
        for k in range(0,len(X),bs):
            j=idx[k:k+bs];A=fwd(P,X[j]);out=A[-1]
            if loss=='mse': g=(out-Y[j][:,None])*2/len(j)
            else:
                e=np.exp(out-out.max(1,keepdims=True));p=e/e.sum(1,keepdims=True);p[np.arange(len(j)),Y[j]]-=1;g=p/len(j)
            t+=1
            for i in range(len(P)-1,-1,-1):
                W,b=P[i];gW=A[i].T@g;gb=g.sum(0)
                if i>0: g=(g@W.T)*(A[i]>0)
                for q,(gr,arr) in enumerate(((gW,W),(gb,b))):
                    mm=m[i][q];vv=v[i][q];mm*=0.9;mm+=0.1*gr;vv*=0.999;vv+=0.001*gr*gr
                    arr-=lr*(mm/(1-0.9**t))/(np.sqrt(vv/(1-0.999**t))+1e-8)
        if ep%5==4: lr*=0.7
    return P
def split(X,Y):
    n=int(len(X)*0.8);return X[:n],Y[:n],X[n:],Y[n:]
# fuel
FX,FY=d['FX'],d['FY'];mu,sd=FX.mean(0),FX.std(0)
Xt,Yt,Xv,Yv=split((FX-mu)/sd,FY)
P=train(mlp_init([4,24,24,1]),Xt,Yt,'mse',40)
pred=fwd(P,Xv)[-1][:,0];naive=FX[int(len(FX)*0.8):,0]
mae=np.abs(pred-Yv).mean();nmae=np.abs(naive-Yv).mean()
print('fuel MAE AI %.4f naive %.4f (frac of anode); samples test %d'%(mae,nmae,len(Yv)))
fuel=dict(mu=mu.tolist(),sd=sd.tolist(),layers=[(W.round(4).tolist(),b.round(4).tolist()) for W,b in P],mae_ai=float(mae),mae_naive=float(nmae))
# classifier
CX,CY=d['CX'],d['CY'];cmu,csd=CX.mean(0),CX.std(0)
Xt,Yt,Xv,Yv=split((CX-cmu)/csd,CY)
P2=train(mlp_init([6,32,32,5]),Xt,Yt,'ce',25)
pr=fwd(P2,Xv)[-1].argmax(1);acc=(pr==Yv).mean()
cm=np.zeros((5,5),int)
for a,b in zip(Yv,pr): cm[a,b]+=1
print('fault acc',acc);print(cm)
rec=(cm.diagonal()/cm.sum(1)).round(3).tolist();print(rec)
clf=dict(mu=cmu.tolist(),sd=csd.tolist(),layers=[(W.round(4).tolist(),b.round(4).tolist()) for W,b in P2],acc=float(acc),recall=rec,cm=cm.tolist(),n=int(len(Yv)))
json.dump(dict(fuel=fuel,clf=clf),open('models.json','w'),separators=(',',':'))
