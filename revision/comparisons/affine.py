"""Fitted score risk at a prespecified null. No evaluation responses enter training."""
from full_sample_gated_simulation import *
nodes,wt=np.polynomial.legendre.leggauss(160)
def job(arg):
    seed,p,n,k=arg
    rng=np.random.default_rng(seed);N=n*5;rho=.2
    slopes=np.arange(-16,17)*.5
    B=np.tanh(nodes[:,None]*slopes)
    signal=np.tanh(nodes*k)
    oracle=.12+(.25+wt@(signal**2)/2)/6
    truth=.12+.25+wt@(signal**2)/2
    def gen(m):
        x=np.column_stack((np.ones(m),rng.choice([-1.,1.],(m,p-1))))
        t=rng.uniform(-1,1,m);z,u=rng.choice([-1.,1.],(2,m))
        f=np.stack((.5*u+z,.5*u-z),axis=1)
        y=.5*u+z*np.tanh(k*t)+rng.uniform(-.6,.6,m)
        d=(f[:,:,None]*x[:,None,:]).reshape(m,-1)
        return x*y[:,None],d,np.hstack([d,d*t[:,None]]),x,z,u,t
    def risk(W,matched=False):
        # E ||x*y - W' D||^2 + rho E||W'D||^2 with E[xx']=I
        blocks=W.reshape(-1,2,p,p)
        a=blocks[:,0]+blocks[:,1];b=blocks[:,0]-blocks[:,1]
        cross=.25*np.trace(a[0])
        energy=.25*np.sum(a[0]**2)+np.sum(b[0]**2)
        if len(a)==2:
            feat=signal if matched else nodes
            cross+=wt@(signal*feat)/2*np.trace(b[1])
            energy+=(.25*np.sum(a[1]**2)+np.sum(b[1]**2))*(wt@(feat**2)/2)
        return truth+((1+rho)*energy-2*cross)/p
    def traces(x,z,u,t,g):
        # Overall trace for X*(.5*U+Z*tanh(sT)), no m x slopes x p tensor
        F=.5*u[:,None]+z[:,None]*np.tanh(t[:,None]*slopes)
        v=(p*np.sum(F*F,axis=0)-np.sum((x.T@F)**2,axis=0)/len(x))/(len(x)-1)
        return v,F.T@np.sum(x*centered(g),axis=1)/(len(x)-1)
    results=[]
    for rep in range(100):
        G,D,E,x,z,u,t=gen(n);H,F,J,X,Z,U,T=gen(N)
        v,c=traces(x,z,u,t,G);w,_=traces(X,Z,U,T,H)
        lam=np.clip(c/(v+rho*w),0,1);i=np.argmin(lam**2*(v+rho*w)-2*lam*c)
        g=.5*lam[i];h=lam[i]*B[:,i]
        gate=.12+(.5-g)**2+rho*g*g+wt@((signal-h)**2+rho*h*h)/2
        def sada(L,R,match=False):
            C=centered(np.vstack((L,R)))
            return risk(np.linalg.pinv(C.T@C/(n+N),hermitian=True,rcond=1e-10)@(L.T@G/n)/(1+rho),match)
        matched=sada(np.hstack((D,D*np.tanh(t*k)[:,None])),np.hstack((F,F*np.tanh(T*k)[:,None])),True)
        results.append([truth,sada(D,F),sada(E,J),gate,oracle,matched])
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool,open('affine.csv','w') as f:
        w=csv.writer(f);w.writerow('p n k labelled SADA interactions gate oracle matched diff se paired_se'.split())
        for j,(p,n,k) in enumerate([(1,400,k) for k in [.5,2,6]]+[(p,n,2) for p in [2,6,12] for n in [80,400]]):
            a=np.vstack(list(pool.map(job,[(523000+j*100+i,p,n,k) for i in range(10)])))
            d=a[:,2]-a[:,3]
            w.writerow([p,n,k,*a.mean(0),d.mean(),d.std(ddof=1)/np.sqrt(len(d)),(a[:,5]-a[:,3]).std(ddof=1)/np.sqrt(len(d))]);f.flush()
