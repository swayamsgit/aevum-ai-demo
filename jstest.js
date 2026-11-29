const {Sim,classify,fuelAI,nextSpeed,M0}=require('./sim.js');const MD=require('./models.json');
let ok=0,n=0,ea=0,en=0,nf=0;
for(let e=0;e<120;e++){const f=[null,'buildup','level','cool','leak'][e%5];const s=new Sim({Ta:20+Math.random()*22,conc:5.2+Math.random()*1.6});if(f){s.inject(f);s.onset=600+Math.random()*7200}
 s.rmT=1.8+Math.random()*2;s.lvT=25+Math.random()*27;s.hT=.05+Math.random()*.35;s.lkT=700+Math.random()*2800;
 const st={v:0,mode:1,profile:'city'};const N=300+Math.floor(Math.random()*240);
 for(let i=0;i<N;i++){const m=s.step(nextSpeed(st));if(s.trueUsed()>=M0)break;if(i>6&&i%4==0){const p=classify(MD,m,s.hist[s.hist.length-6]);const k=p.indexOf(Math.max(...p));n++;if(k==s.truth())ok++}
  if(i>10&&i%15==0&&!f){const t=s.trueUsed()/M0;ea+=Math.abs(fuelAI(MD,s)-t);en+=Math.abs(s.coul/M0-t);nf++}}}
console.log('JS fault acc',(ok/n).toFixed(3),'n',n,'fuel MAE AI',(ea/nf).toFixed(4),'naive',(en/nf).toFixed(4));
