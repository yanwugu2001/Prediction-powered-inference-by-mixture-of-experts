import {WebR} from 'webr';
import fs from 'node:fs';
const r=new WebR();await r.init();
for(let f of ['BBsolve','dfsane','numDeriv','num2Deriv','sada_ee']){
await r.FS.writeFile('/tmp/'+f+'.R',fs.readFileSync(f+'.R'));await r.evalRVoid('source("/tmp/'+f+'.R")')}
await r.evalRVoid('one=function(d){a=sada_ee(d[1:800,2],d[1:800,3:4],d[-(1:800),3:4],cbind(1,d[1:800,1]),cbind(1,d[-(1:800),1]),function(beta,X,Y) X*(Y-plogis(drop(X%*%beta))),beta_init=c(0,0));c(a$est[2],diff(a$ci[2,]),a$bbsolve_prelim$convergence,a$bbsolve_sada$convergence)}');
for(let i=Number(process.argv[2]);i<40;i+=Number(process.argv[3])){
const k=6+i%2;const data=fs.readFileSync('case'+k+'_'+Math.floor(i/2)+'.bin')
await r.FS.writeFile('/tmp/block',data);
await r.evalRVoid('x=array(readBin("/tmp/block",what="double",n=1920000),c(4,4800,100))');
if(i<4)console.log(await (await r.evalR('one(t(x[,,1]))')).toArray())
let a=await r.evalR('as.numeric(vapply(1:100,function(j) tryCatch(one(t(x[,,j])),error=function(e)rep(NA_real_,4)),numeric(4)))');
let v=await a.toArray();await r.destroy(a);
let rows=[];for(let j=0;j<400;j+=4)rows.push(v.slice(j,j+4).join(','));
fs.writeFileSync('ee'+i+'.csv',rows.join('\n')+'\n');console.log(i)
}
await r.close()
