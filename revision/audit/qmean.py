from qrun import *
def compare(arg):
    seed,n,N=arg
    rng=np.random.default_rng(seed);r=n/N
    def draw(m,label):
        x,y=rng.uniform(-1,1,(m,2)).T
        if label:g=x+y+rng.uniform(-.5,.5,m)
        f=x+.2*y+.15;h=.2*x+y-.15
        return (g if label else None),np.array([f,h])
    def V(p,m):return p*(1-p)*m/(m-1)
    def moments(F):
        return np.array([cdf(F[0]),cdf(F[1]),cdf(F.max(axis=0))])
    def var(p,b):return b[0]**2*(p[0]-p[0]**2)+b[1]**2*(p[1]-p[1]**2)+2*b[0]*b[1]*(p[2]-p[0]*p[1])
    rows=[]
    for j in range(125):
        y,f=draw(n,True);_,h=draw(N,False)
        points=np.unique(np.concatenate([y,f.ravel(),h.ravel(),[0.]]))
        t=points[:-1];width=np.diff(points);zero=np.searchsorted(t,0.)
        def cdf(x):return np.searchsorted(np.sort(x),t,side='right')/len(x)
        l=moments(f);u=moments(h)
        py=cdf(y)
        cross=np.array([cdf(np.maximum(y,z)) for z in f])-py*l[:2]
        def proj(d):
            # Pseudoinverse of binary 2x2 covariance, closed form on rank-one cells.
            a,b,c=d
            c=c-a*b;a=a*(1-a);b=b*(1-b)
            det=a*b-c*c;tr=a+b
            ok=det>1.e-12*tr**2
            v,w=cross/(1+r)
            den=np.where(ok,det,np.where(tr>0,tr**2,1))
            return np.array([np.where(ok,b*v-c*w,a*v+c*w),np.where(ok,a*w-c*v,c*v+b*w)])/den
        def test(B,official=False):
            score=py-.5+((u[:2]-l[:2])*B).sum(0)
            val=(py*(1-py)+var(l,B)-2*(cross*B).sum(0))/(n-1)+var(u,B)/(N-1)
            if official:
                score=py-.5+((u[:2]-l[:2])*B).sum(0)*(n+N-1)/(n+N)*n/(n-1)
                val=(py*(1-py)-(cross*proj(l)).sum(0))/(n-1)
            acc=abs(score)<=Z975*np.sqrt(np.maximum(val,0.))
            return float(acc[zero]),width[acc].sum()
        pp=min([test(v[:,None]) for v in np.eye(2)],key=lambda x:x[1])
        rows.append([*pp,*test(proj((l+r**-1*u)/(1+r**-1)),True)])
    return rows

if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool, open('qmean.csv','w') as out:
    print('ratio,coverage,length',file=out)
    for r,i in [(5,4),(10,6),(20,5),(50,7)]:
        a=np.vstack(list(pool.map(compare,[(20261299+i*100+j,400,400*r) for j in range(8)])))
        print(r,*a.mean(0)[2:],sep=',',file=out,flush=True)
