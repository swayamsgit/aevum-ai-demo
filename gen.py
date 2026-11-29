import numpy as np, json
from sim import *
rng=np.random.default_rng(7)
def episode(faultp=0.5,hours=None):
    Ta=rng.uniform(15,48);conc=rng.uniform(5.2,6.8)
    f=None
    if rng.random()<faultp: f=rng.choice(['buildup','level','cool','leak'])
    n=int((hours or rng.uniform(1,9))*60)
    s=Sim(rng,Ta,conc,f,onset=rng.uniform(600,n*60*0.7) if f else 0)
    s.rmT=rng.uniform(1.8,3.8);s.lvT=rng.uniform(25,52);s.hT=rng.uniform(0.05,0.4);s.lkT=rng.uniform(700,3500)
    sp=drive(rng,n)
    return s,sp
# fuel model data
FX=[];FY=[]
for e in range(1500):
    s,sp=episode(0.1)
    for i,v in enumerate(sp):
        s.step(v)
        if s.true_used()>=M0: break
        if i>10 and i%15==0:
            h=s.t/3600
            FX.append([s.coul/M0,h,s.Tint/s.n,s.H2int/s.n]);FY.append(s.true_used()/M0)
FX=np.array(FX);FY=np.array(FY)
# fault data
CX=[];CY=[]
for e in range(1200):
    s,sp=episode(0.8)
    for i,v in enumerate(sp):
        s.step(v)
        if s.true_used()>=M0: break
        if i>6 and i%4==0:
            m=s.hist[-1];p=s.hist[-6]
            CX.append([m['I'],m['V'],m['T'],(m['T']-p['T'])/5,m['H2'],m['L']]);CY.append(s.label())
CX=np.array(CX);CY=np.array(CY)
np.savez('data.npz',FX=FX,FY=FY,CX=CX,CY=CY)
print(FX.shape,CX.shape,np.bincount(CY))
