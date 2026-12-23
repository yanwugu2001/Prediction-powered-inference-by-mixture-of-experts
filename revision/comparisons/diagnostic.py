from qrun import *
def trial(job):
    n,seed=job
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(625):
        x,y=rng.uniform(-1,1,(2,n))
        g=(x+y+rng.uniform(-.5,.5,n)<=0).astype(float)
        def count(x,y):
            a=x+.2*y+.15;b=.2*x+y-.15
            # H(w) flips once. Count for each of 21 equally spaced w.
            k=np.clip(np.ceil(-20*b/(a-b)),0,21).astype(int)
            return (a>b).sum()+np.cumsum(np.bincount(k,weights=np.where(a>b,-1,1),minlength=22))[:21]
        hl=count(x,y);ab=count(x[g>0],y[g>0]);hu=count(*rng.uniform(-1,1,(2,20*n)))
        l=np.r_[hl,0]/n;u=np.r_[hu,0]/(20*n);p=g.mean()
        v=(p+l-2*np.r_[ab,0]/n-(p-l)**2)/(n-1)+u*(1-u)/(20*n-1)
        s=p-.5+u-l
        j=v.argmin()
        out.append([s[j],v[j],s[10],v[10],s[-1],v[-1],j])
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool,open('diagnostic.csv','w') as f:
        w=csv.writer(f);w.writerow('n method coverage bias SD RMSSE ratio center_freq'.split())
        for n in [200,400,800,1600]:
            a=np.vstack(list(pool.map(trial,[(n,20270000+10*n+j) for j in range(8)])))
            for i,m in enumerate(['MOE','fixed','labelled']):
                s,v=a[:,2*i:2*i+2].T
                w.writerow([n,m,(abs(s)<=Z975*np.sqrt(v)).mean(),s.mean(),s.std(ddof=1),np.sqrt(v.mean()),np.sqrt(v.mean())/s.std(ddof=1),(a[:,-1]==10).mean()])
            f.flush()
