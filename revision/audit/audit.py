from full_sample_gated_simulation import *
def audit(idx,sc,seed):
 rng=np.random.default_rng(seed);n,m=400,2000;N=n+m
 for rep in range(250):
    x,y,f=draw(rng,n,sc);z,_,h=draw(rng,m,sc)
    b=np.linalg.lstsq(x,y,rcond=None)[0]
    def scores(x,f,b):return np.column_stack([x*(v-x@b)[:,None] for v in f.T])
    G=x*(y-x@b)[:,None]
    L,U=scores(x,f,b),scores(z,h,b)
    D=centered(np.vstack([L,U]))
    H=(x.T@x+z.T@z)/N
    F=np.linalg.inv(H)
    B=centered(L).T@centered(G)/(n-1)
    C=np.cov(L.T)
    X=x.T@x/n;Z=z.T@z/m
    R=np.linalg.solve(C,B)
    V=F@(np.cov(G.T)/n-B.T@R*(1/n-1/N))@F
    offw=2*Z975*np.sqrt(V[1,1])
    W0=m/N*R
    W1=m/N*np.linalg.pinv(D.T@D/N,rcond=1e-10)@(L.T@G/n)
    row=[idx*250+rep+1,b[1],np.linalg.cond(C),offw]
    for W in [W1,W0]:
        J=X+W.reshape(2,2,2).sum(0).T@(Z-X)
        Cxy=x.T@y/n+W.T@((z.T@h/m-x.T@f/n).T.ravel())
        a=np.linalg.solve(J,Cxy)
        l=scores(x,f,a)@W;u=scores(z,h,a)@W
        r=x*(y-x@a)[:,None]-l
        assert np.linalg.norm(r.mean(0)+u.mean(0))<1e-5
        def width(v,r,u):return 2*Z975*np.sqrt((r@v).var(ddof=1)/n+(u@v).var(ddof=1)/m)
        jac=np.linalg.inv(J)[1]
        row.extend([a[1],np.linalg.cond(J),width(jac,r,u),width(F[1],r,u),width(jac,G-L@W,U@W),width(F[1],G-L@W,U@W),np.linalg.norm(W),np.linalg.det(J)])
    yield row
for i,sc in enumerate(['smooth','sharp','homogeneous','shared']):
 a=np.array([v for j in range(8) for v in audit(j,sc,20261219+(6+i)*100+j)])
 np.savetxt(sc+'.csv',a,delimiter=',')
 print(sc,'maxcond',max(a[:,2]), 'rank',sum(a[:,2]>1/np.finfo(float).eps))
 for name,k,j in [('original',4,6),('pooled+pilot',4,9),('labelled+J',12,14),('official',12,3)]:
    w=a[:,j];b=a[:,k]
    print(name,*np.round([w.mean(),np.median(w),np.quantile(w,.99),w.max(),(np.abs(b-.5)<=w/2).mean(),np.max(abs(b-.5))],6))
 if i==1:
    print('extreme',a[a[:,6].argmax()]);print('other',a[a[:,3].argmax()]);print('counts',[(t,sum(a[:,6]>t)) for t in [1,10,100]])
    print('orig se step',np.median(a[:,[6,7,8,9]],axis=0))
