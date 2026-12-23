from full_sample_gated_simulation import *
def test(job):
    seed,n,task,sc=job
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(250):
        r,y,f=draw(rng,n,sc);t,_,h=draw(rng,n*5,sc)
        x=r[:,:task+1];z=t[:,:task+1]
        b=np.linalg.lstsq(x,y,rcond=None)[0]
        a=np.linalg.inv(x.T@x/n)[task]
        l=x@a;u=z@a
        _,(g,p)=fit_gate_2expert(r,t,f,h,l*(y-x@b),l,u,-l*(x@b),-u*(z@b),.2)
        est,var=solve_z_and_sandwich(x,y,z,g(r,f),g(t,h),p,False,task)
        out.append([est-task*.5,np.sqrt(var)])
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool,open('gate_check.csv','w') as f:
        w=csv.writer(f);w.writerow('task design n coverage bias sd rmsse ratio'.split())
        for j,(task,sc) in enumerate([(0,'shared'),(0,'smooth'),(0,'homogeneous'),(1,'shared')]):
            for n in [400,800,1600]:
                a,s=np.vstack(list(pool.map(test,[(3210000+j*100000+n*30+i,n,task,sc) for i in range(20)]))).T
                sd=a.std(ddof=1);se=np.sqrt(np.mean(s*s))
                w.writerow([task,sc,n,np.mean(abs(a)<=Z975*s),a.mean(),sd,se,se/sd]);f.flush()
