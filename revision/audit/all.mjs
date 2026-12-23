import {WebR} from 'webr';
import fs from 'node:fs';
const r=new WebR();await r.init();
await r.FS.writeFile('/tmp/sada_ols.R',fs.readFileSync('sada_ols.R'));
await r.evalRVoid('source("/tmp/sada_ols.R"); one=function(d){a=sada_ols(d[1:400,2],d[1:400,3:4],d[401:2400,3:4],d[1:400,1,drop=FALSE],d[401:2400,1,drop=FALSE]); c(a$est[2],a$ci_length[2])}');
for(const name of ['sharp','smooth','homogeneous','shared']){
let rows=[];
for(let i=0;i<20;i++){
await r.FS.writeFile('/tmp/block',fs.readFileSync(name+i+'.bin'));
let a=await r.evalR('x=array(readBin("/tmp/block",what="double",n=960000),c(4,2400,100)); as.numeric(vapply(1:100,function(j) tryCatch(one(t(x[,,j])),error=function(e)c(NA_real_,NA_real_)),numeric(2)))');
let v=await a.toArray();await r.destroy(a);
for(let j=0;j<200;j+=2)rows.push(v[j]+','+v[j+1]);
}
fs.writeFileSync(name+'R.csv',rows.join('\n'));console.log(name)
}
await r.close()
