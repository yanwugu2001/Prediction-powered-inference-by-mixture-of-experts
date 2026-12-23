import {WebR} from 'webr';
import fs from 'node:fs';
const r=new WebR();await r.init();
async function source(f){await r.FS.writeFile('/tmp/'+f,fs.readFileSync(f));await r.evalRVoid('source("/tmp/'+f+'")')}
await source('sada_mean.R')
await r.evalRVoid('one=function(d){a=sada_mean(d[1:400,2],d[1:400,3:4],d[-(1:400),3:4]); c(a$est,a$ci_length)}');
for(let k=0;k<6;k++){
let rows=[];
for(let i=0;i<20;i++){
const data=fs.readFileSync('case'+k+'_'+i+'.bin')
await r.FS.writeFile('/tmp/block',data);
let a=await r.evalR('x=array(readBin("/tmp/block",what="double",n='+data.length/8+'),c(4,'+data.length/3200+',100)); as.numeric(vapply(1:100,function(j) tryCatch(one(t(x[,,j])),error=function(e)c(NA_real_,NA_real_)),numeric(2)))');
let v=await a.toArray();await r.destroy(a);
for(let j=0;j<200;j+=2)rows.push(v[j]+','+v[j+1]);
}
fs.writeFileSync('mean'+k+'R.csv',rows.join('\n'));console.log(k)
}
await r.close()
