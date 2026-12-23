"""Same streams as full_sample_gated_simulation.py --workers 8. SADA sec 3, MultiPPI app C."""
from full_sample_gated_simulation import *
def named(x,y,z,f,h,binary):
    n,N=len(y),len(z)
    p=x.shape[1]
    b=bernoulli_root(x,y) if binary else np.linalg.lstsq(x,y,rcond=None)[0]
    def pred(d,b): return expit(d@b) if binary else d@b
    def S(d,F,b):return ((F-pred(d,b)[:,None])[:,:,None]*d[:,None,:]).reshape(len(d),-1)
    def J(d,b):
        u=pred(d,b)
        return (d.T*(u*(1-u)) if binary else d.T)@d/len(d)
    L,U=S(x,f,b),S(z,h,b)
    G=x*(y-pred(x,b))[:,None]
    D=centered(np.vstack((L,U)))
    W=N/(N+n)*np.linalg.pinv(D.T@D/(n+N),rcond=1e-10)@(L.T@G/n)
    def solve(W):
        a=b.copy()
        for _ in range(40):
            l=S(x,f,a)@W
            u=S(z,h,a)@W
            r=x*(y-pred(x,a))[:,None]-l
            eq=r.mean(0)+u.mean(0)
            j=J(x,a)
            jac=j+W.reshape(2,p,p).sum(0).T@(J(z,a)-j)
            if np.max(abs(eq))<1e-10:break
            step=np.linalg.solve(jac,eq)
            for k in range(20):
                c=a+step*2.**(-k)
                err=x.T@(y-pred(x,c))/n+(S(z,h,c).mean(0)-S(x,f,c).mean(0))@W
                if np.linalg.norm(err)<np.linalg.norm(eq):
                    a=c
                    break
            else:return np.nan,np.nan
        else:return np.nan,np.nan
        v=np.linalg.inv(jac)[-1]
        return a[-1],(r@v).var(ddof=1)/n+(u@v).var(ddof=1)/N
    out={'SADA':solve(W)}
    # Equation (8), labelled pilot, first expert fixed ex ante.
    inv=np.linalg.inv(J(x,b))
    gl=centered(G@inv)
    dl=centered(L[:,:p]@inv)
    pooled=centered(np.vstack((L[:,:p],U[:,:p]))@inv)
    power=np.clip((gl*dl).sum()/(n-1)/((1+n/N)*(pooled**2).sum()/(n+N-1)),0.,1.)
    out['PPI++']=solve_z_and_sandwich(x,y,z,f[:,0],h[:,0],power,binary,p-1)
    # Signed global prediction mixture with power one, frozen at labelled pilot.
    tx=x@inv[-1];tz=z@inv[-1]
    A=centered(tx[:,None]*f);B=centered(tz[:,None]*h)
    gram=A.T@A/(n-1)+(n/N)*B.T@B/(N-1)
    rhs=A.T@(tx*y)/(n-1)+(n/N)*B.T@(tz*pred(z,b))/(N-1)
    beta=np.linalg.pinv(gram,rcond=1e-10)@rhs
    out['Global']=solve_z_and_sandwich(x,y,z,f@beta,h@beta,1.,binary,p-1)
    if p>1:
        out['SADA sensitivity']=solve(N/(n+N)*np.linalg.pinv(D.T@D/(n+N),rcond=1e-4)@(L.T@G/n))
    if p==1:
        w=N/(N+n)*np.linalg.pinv(centered(f).T@centered(f),rcond=1e-10)@centered(f).T@(y-y.mean())
        out['MultiPPI']=((y-f@w).mean()+(h@w).mean(),(y-f@w).var(ddof=1)/n+(h@w).var(ddof=1)/N)
    ppis=[solve_z_and_sandwich(x,y,z,f[:,i],h[:,i],1.,binary,p-1) for i in range(2)]
    out['PPI-best']=min(ppis,key=lambda t:t[1])
    out['PPI-mean']=solve_z_and_sandwich(x,y,z,f.mean(1),h.mean(1),1.,binary,p-1)
    out['Labelled']=solve_z_and_sandwich(x,y,None,None,None,0.,binary,p-1)
    return out
def chunk(job):
    seed,task,sc,n,N=job
    rng=np.random.default_rng(seed)
    binary=task=='logistic slope'
    res=[]
    for _ in range(250):
        x,y,f=draw(rng,n,sc,binary)
        z,_,h=draw(rng,N,sc,binary)
        if task=='mean': x,z=x[:,:1],z[:,:1]
        res.append(named(x,y,z,f,h,binary))
    return res
if __name__=='__main__':
    old=[r for r in csv.DictReader(open('full_sample_gated_results.csv')) if r['method']=='Labelled only (full)']
    with ProcessPoolExecutor(7) as pool,open('named.csv','w') as out:
        w=csv.writer(out); w.writerow('task scenario n N method coverage width se_sd bias failures median maximum'.split())
        for i,r in enumerate(old):
            t,s,n,N=r['task'],r['scenario'],int(r['n']),int(r['N'])
            truth={'mean':0,'linear slope':.5,'logistic slope':binary_truth()}[t]
            runs=sum(pool.map(chunk,[(20261219+100*i+j,t,s,n,N) for j in range(8)]),[])
            for m in runs[0]:
                a,v=np.array([k[m] for k in runs]).T
                ok=np.isfinite(a)&np.isfinite(v);a,v=a[ok],v[ok]
                hw=Z975*np.sqrt(v)
                cov=np.mean(abs(a-truth)<=hw)
                if m=='Labelled':assert abs(cov-float(r['coverage']))<1e-6 and abs(2*hw.mean()-float(r['width']))<.000051
                w.writerow([t,s,n,N,m,cov,2*hw.mean(),np.sqrt(v.mean())/a.std(ddof=1),a.mean()-truth,2000-len(a),np.median(2*hw),max(2*hw)])
            print(i,flush=True);out.flush()
