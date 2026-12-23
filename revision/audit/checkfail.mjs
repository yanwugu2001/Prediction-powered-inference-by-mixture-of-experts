import {WebR} from 'webr';
import fs from 'node:fs';
const r=new WebR();await r.init();
await r.FS.writeFile('/tmp/sada_ols.R',fs.readFileSync('sada_ols.R'));
await r.evalRVoid('source("/tmp/sada_ols.R")');
for(const name of ['sharp','smooth','homogeneous','shared']){
 if(!fs.existsSync(name+'R.csv'))continue;
 for(const [i,s] of fs.readFileSync(name+'R.csv','utf8').split('\n').entries()){
 if(!s.includes('null'))continue;
 await r.FS.writeFile('/tmp/block',fs.readFileSync(name+Math.floor(i/100)+'.bin'));
 let a=await r.evalR('d=t(array(readBin("/tmp/block",what="double",n=960000),c(4,2400,100))[,,'+(1+i%100)+']); tryCatch(sada_ols(d[1:400,2],d[1:400,3:4],d[401:2400,3:4],d[1:400,1,drop=FALSE],d[401:2400,1,drop=FALSE]),error=function(e)conditionMessage(e))');
 console.log(name,i+1,await a.toArray())
 }}
await r.close()
