import numpy as np, math
NS=30; M0=1500.0; G_PER_AH=0.335; E0=1.45
def vcell(I,T,rm):
    return E0-0.08*math.log(1+max(I,0))-0.01*rm*(1+0.012*(25-T))*I - (0.0 if T>0 else 0)
def power_w(v): return 180+9.5*v+0.012*v**3
def amps(P,T,rm):
    I=P/(NS*1.0)
    for _ in range(4):
        V=max(vcell(I,T,rm),0.3); I=min(P/(NS*V),45.0)
    return I
def corr_gph(T,conc=6.0): return 0.12*NS*math.exp(0.07*(min(T,80)-25))*(conc/6.0)
class Sim:
    def __init__(s,rng,Ta=30,conc=6.0,fault=None,onset=0,dt=60.0):
        s.r=rng;s.Ta=Ta;s.conc=conc;s.dt=dt;s.t=0;s.T=Ta+2;s.level=98.0;s.rm=1.0;s.leak=0.0;s.h=0.003
        s.coul=0.0;s.corr=0.0;s.fault=fault;s.onset=onset;s.v=0.0;s.Tint=0;s.H2int=0;s.n=0
        s.hist=[];s.Wh=0.0;s.km=0.0
    def label(s):
        if s.leak>250: return 4
        if s.h<0.0022: return 3
        if s.level<66: return 2
        if s.rm>1.35: return 1
        return 0
    def step(s,speed):
        dt=s.dt;s.t+=dt
        if s.fault and s.t>=s.onset:
            k=min(1.0,(s.t-s.onset)/1800.0)
            if s.fault=='buildup': s.rm=1+ (s.rmT-1)*k
            if s.fault=='level': s.level=98-(98-s.lvT)*k
            if s.fault=='cool': s.h=0.003*(1-(1-s.hT)*k)
            if s.fault=='leak': s.leak=s.lkT*k
        P=power_w(speed) if speed>0 else 40.0
        I=amps(P,s.T,s.rm) if speed>0 else 1.0
        V=vcell(I,s.T,s.rm)
        if s.level<60: V-=0.0006*(60-s.level)*(1+0.2*I/10)
        waste=max(E0-V,0)*I*NS+ (I*I*0.002*NS)
        s.T+=dt*(0.00014*waste - s.h*(s.T-s.Ta)); 
        c=corr_gph(s.T,s.conc)
        s.coul+=I*NS*G_PER_AH*dt/3600; s.corr+=c*dt/3600
        s.level-=0.0006*dt/60 + (0.0 if s.fault!='level' else 0)
        s.level=max(s.level,5)
        h2=15+35*c+s.leak
        # sensors with noise
        r=s.r
        m=dict(I=I+r.normal(0,0.3),V=V+r.normal(0,0.008),T=s.T+r.normal(0,0.4),H2=max(h2*(1+r.normal(0,0.05))+r.normal(0,8),0),L=s.level+r.normal(0,0.4),speed=speed)
        s.Tint+=m['T'];s.H2int+=m['H2'];s.n+=1
        s.Wh+=P*dt/3600; s.km+=speed*dt/3600
        s.hist.append(m); return m
    def true_used(s): return s.coul+s.corr
def drive(rng,n):
    v=0;out=[]; mode=rng.integers(0,3); 
    for i in range(n):
        if rng.random()<0.02: mode=rng.integers(0,3)
        tgt=[0,rng.uniform(15,35),rng.uniform(30,50)][mode] if rng.random()<0.1 else None
        if tgt is not None: v=0.6*v+0.4*tgt
        else: v=max(0,v+rng.normal(0,3))
        v=min(v,55); out.append(v)
    return out
