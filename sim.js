const NS=30,M0=1500,GPA=0.335,E0=1.45;
const LABELS=['Normal','Hydroxide build-up','Low electrolyte','Cooling failure','Hydrogen leak'];
function gauss(){let u=0,v=0;while(!u)u=Math.random();v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)}
function vcell(I,T,rm){return E0-0.08*Math.log(1+Math.max(I,0))-0.01*rm*(1+0.012*(25-T))*I}
function powerW(v){return 180+9.5*v+0.012*v**3}
function amps(P,T,rm){let I=P/NS;for(let i=0;i<4;i++){const V=Math.max(vcell(I,T,rm),0.3);I=Math.min(P/(NS*V),45)}return I}
function corr(T,conc){return 0.12*NS*Math.exp(0.07*(Math.min(T,80)-25))*(conc/6)}
class Sim{
 constructor(o={}){this.Ta=o.Ta??30;this.conc=o.conc??6;this.reset()}
 reset(){this.t=0;this.T=this.Ta+2;this.level=98;this.rm=1;this.leak=0;this.h=0.003;this.coul=0;this.corrG=0;this.fault=null;this.onset=0;
  this.Tint=0;this.H2int=0;this.n=0;this.hist=[];this.Wh=0;this.km=0;this.Vsum=0;this.Vn=0;this.rmT=2.6;this.lvT=35;this.hT=0.15;this.lkT=2000;this.ema=null}
 inject(f){this.fault=f;this.onset=this.t;this.rmT=1.9+Math.random()*1.5;this.lvT=28+Math.random()*20;this.hT=0.08+Math.random()*.2;this.lkT=1100+Math.random()*2200}
 clear(){this.fault=null;this.rm=1;this.leak=0;this.h=0.003;this.level=98}
 truth(){if(this.leak>250)return 4;if(this.h<0.0022)return 3;if(this.level<66)return 2;if(this.rm>1.35)return 1;return 0}
 step(speed,dt=60){
  this.t+=dt;
  if(this.fault){const k=Math.min(1,(this.t-this.onset)/1800);
   if(this.fault==='buildup')this.rm=1+(this.rmT-1)*k;
   if(this.fault==='level')this.level=Math.min(this.level,98-(98-this.lvT)*k);
   if(this.fault==='cool')this.h=0.003*(1-(1-this.hT)*k);
   if(this.fault==='leak')this.leak=this.lkT*k}
  const P=speed>0?powerW(speed):40,I=speed>0?amps(P,this.T,this.rm):1;
  let V=vcell(I,this.T,this.rm);if(this.level<60)V-=0.0006*(60-this.level)*(1+0.2*I/10);
  const waste=Math.max(E0-V,0)*I*NS+I*I*0.002*NS;
  this.T+=dt*(0.00014*waste-this.h*(this.T-this.Ta));
  const c=corr(this.T,this.conc);
  this.coul+=I*NS*GPA*dt/3600;this.corrG+=c*dt/3600;
  this.level=Math.max(5,this.level-0.0006*dt/60);
  const h2=15+35*c+this.leak;
  const m={I:I+gauss()*0.3,V:V+gauss()*0.008,T:this.T+gauss()*0.4,H2:Math.max(h2*(1+gauss()*0.05)+gauss()*8,0),L:this.level+gauss()*0.4,speed,P};
  this.Tint+=m.T;this.H2int+=m.H2;this.n++;this.Wh+=P*dt/3600;this.km+=speed*dt/3600;
  if(speed>0){this.Vsum+=V;this.Vn++}
  if(speed>0){const wk=P/speed;this.ema=this.ema==null?wk:0.97*this.ema+0.03*wk}
  this.hist.push(m);if(this.hist.length>400)this.hist.shift();
  return m}
 trueUsed(){return this.coul+this.corrG}
}
function mlp(layers,x){let a=x;for(let i=0;i<layers.length;i++){const[W,b]=layers[i];const o=new Array(b.length);for(let j=0;j<b.length;j++){let s=b[j];for(let k=0;k<a.length;k++)s+=a[k]*W[k][j];o[j]=(i<layers.length-1&&s<0)?0:s}a=o}return a}
function softmax(z){const m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s)}
function classify(MD,m,p){const c=MD.clf;const x=[m.I,m.V,m.T,(m.T-p.T)/5,m.H2,m.L].map((v,i)=>(v-c.mu[i])/c.sd[i]);return softmax(mlp(c.layers,x))}
function fuelAI(MD,s){const f=MD.fuel;if(s.n<5)return s.coul/M0;const x=[s.coul/M0,s.t/3600,s.Tint/s.n,s.H2int/s.n].map((v,i)=>(v-f.mu[i])/f.sd[i]);return Math.min(1,Math.max(s.coul/M0,mlp(f.layers,x)[0]))}
function rangeKm(s,usedFrac,coulG,usedG){const Vavg=s.Vn?s.Vsum/s.Vn:1.0;const rem=(1-usedFrac)*M0;const eta=usedG>1?Math.min(1,Math.max(0.5,coulG/usedG)):0.9;const wh=rem*2.98*Vavg*(s.n<5?0.9:eta);return wh/(s.ema||30)}
function nextSpeed(st){ // st:{v,mode,profile}
 if(st.profile==='idle'){st.v=0;return 0}
 if(st.profile==='highway'){st.v=Math.min(58,Math.max(40,st.v*0.8+0.2*50+gauss()*2));return st.v}
 if(Math.random()<0.02)st.mode=Math.floor(Math.random()*3);
 if(Math.random()<0.1){const tg=[0,15+Math.random()*20,30+Math.random()*20][st.mode];st.v=0.6*st.v+0.4*tg}else st.v=Math.max(0,st.v+gauss()*3);
 st.v=Math.min(st.v,55);return st.v}
if(typeof module!=='undefined')module.exports={Sim,mlp,softmax,classify,fuelAI,rangeKm,nextSpeed,LABELS,M0};
