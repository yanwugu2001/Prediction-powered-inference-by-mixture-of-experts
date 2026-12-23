from named import *
# Independent replay of the sharp regression case via SVD on the stacked design.
def check(seed):
    rng=np.random.default_rng(seed)
    ans=[]
    for _ in range(250):
        x,y,f=draw(rng,400,'sharp');z,_,h=draw(rng,2000,'sharp')
        b=np.linalg.lstsq(x,y,rcond=None)[0]
        def D(d,f,b):return ((f-(d@b)[:,None])[:,:,None]*d[:,None,:]).reshape(len(d),-1)
        L,U=D(x,f,b),D(z,h,b)
        B=centered(np.vstack([L,U]))
        _,s,V=np.linalg.svd(B,full_matrices=False)
        I=s**2>1e-10*s[0]**2
        W=2000*(V[I].T/s[I]**2)@V[I]@(L.T@(x*(y-x@b)[:,None])/400)
        J=x.T@x/400+W.reshape(2,2,2).sum(0).T@(z.T@z/2000-x.T@x/400)
        C=b+np.linalg.solve(J,(U.mean(0)-L.mean(0))@W)
        v=np.linalg.inv(J)[1]
        se=np.sqrt(((x*(y-x@C)[:,None]-D(x,f,C)@W)@v).var(ddof=1)/400+((D(z,h,C)@W)@v).var(ddof=1)/2000)
        ans.append([2*Z975*se,np.linalg.cond(J),s[0]/s[-1]])
    return ans
if __name__=='__main__':
    a=np.vstack([check(20261219+700+i) for i in range(8)])
    print(a.mean(0),a[a[:,0].argmax()],np.median(a,0))
    np.savetxt('stability.csv',a,delimiter=',',header='width,jacobian_condition,design_condition')
