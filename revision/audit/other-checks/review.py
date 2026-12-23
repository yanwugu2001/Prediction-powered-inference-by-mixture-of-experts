from named import *
def rep(job):
 i,j=job
 rng=np.random.default_rng(20261219+i*100+j)
 bin=i>=10
 n=800 if bin else 400
 N=5*n
 sc=['smooth','sharp','homogeneous','shared','smooth','homogeneous'][i-6]
 rows=[]
 for _ in range(250):
    x,y,f=draw(rng,n,sc,bin);z,_,h=draw(rng,N,sc,bin)
    b=bernoulli_root(x,y) if bin else np.linalg.lstsq(x,y,rcond=None)[0]
    l=expit(x@b) if bin else x@b;u=expit(z@b) if bin else z@b
    J=(x.T*(l*(1-l)) if bin else x.T)@x/n
    inv=np.linalg.inv(J)
    G=centered((x*(y-l)[:,None])@inv)
    row=[]
    for mask in [slice(None),slice(1,2)]:
        D=(x*(f[:,0]-l)[:,None])@inv;E=(z*(h[:,0]-u)[:,None])@inv
        power=np.clip(np.sum(G[:,mask]*centered(D)[:,mask])/(n-1)/(1.2*np.sum(centered(np.vstack([D,E]))[:,mask]**2)/(n+N-1)),0,1)
        a,v=solve_z_and_sandwich(x,y,z,f[:,0],h[:,0],power,bin,1)
        row.extend([a,Z975*np.sqrt(v),power])
    tx=x@inv[-1];tz=z@inv[-1];A=centered(tx[:,None]*f);B=centered(tz[:,None]*h)
    gram=A.T@A/(n-1)+.2*B.T@B/(N-1)
    beta=np.linalg.pinv(gram,rcond=1e-10)@(A.T@(tx*y)/(n-1)+.2*B.T@(tz*u)/(N-1))
    pred=np.r_[f@beta,h@beta]
    row.extend([np.linalg.norm(beta),np.mean((pred>1)|(pred<0)),np.linalg.cond(gram)])
    rows.append(row)
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool,open('ppicheck.csv','w') as out:
    wr=csv.writer(out);wr.writerow('design trace_coverage trace_width slope_coverage slope_width max_beta outside max_cond'.split())
    for i in range(6,12):
        a=np.vstack(list(pool.map(rep,[(i,j) for j in range(8)])));t=binary_truth() if i>=10 else .5
        wr.writerow([i,*[z for k in [0,3] for z in [np.mean(abs(a[:,k]-t)<=a[:,k+1]),2*a[:,k+1].mean()]],max(a[:,6]),a[:,7].mean(),max(a[:,8])]);out.flush()
