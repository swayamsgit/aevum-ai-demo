const {Sim,classify,nextSpeed}=require('./sim.js');const MD=require('./models.json');
function run(Ta,pf,fault,N=480){const s=new Sim({Ta,conc:6});const st={v:0,mode:1,profile:pf};if(fault)s.inject(fault),s.onset=3600;
 let c=-1,n=0,k=0,raw=0,shown=0,tot=0,first=null,lat=null;
 for(let i=0;i<N;i++){const m=s.step(nextSpeed(st));if(s.trueUsed()>=1500)break;if(i<8)continue;
  const p=classify(MD,m,s.hist[s.hist.length-6]);const k0=p.indexOf(Math.max(...p));if(k0===c)n++;else{c=k0;n=1}if(n>=3)k=k0;tot++;
  if(!fault){if(k0)raw++;if(k)shown++}else if(k&&first==null){first=s.t;} }
 return fault?{first:first,onset:3600,truthAt:null}:{raw:raw/tot,shown:shown/tot,tot}}
for(const Ta of [25,35,42,45])for(const pf of ['city','highway']){let r=0,sh=0;for(let e=0;e<30;e++){const x=run(Ta,pf,null);r+=x.raw;sh+=x.shown}console.log('normal Ta',Ta,pf,'raw alarm %',(r/30*100).toFixed(1),'shown %',(sh/30*100).toFixed(1))}
for(const f of ['buildup','level','cool','leak']){let d=[],miss=0;for(let e=0;e<30;e++){const x=run(25+Math.random()*15,'city',f);if(x.first==null)miss++;else d.push((x.first-3600)/60)}console.log(f,'detected',30-miss,'/30; median delay min after onset',d.sort((a,b)=>a-b)[Math.floor(d.length/2)])}
