"""Paired Bernoulli experiment. Exact cell counts replace replicated rows."""
import numpy as np, csv
from itertools import product
def sig(x):return 1/(1+np.exp(-x))
def run(n,ratio,k,B=5000):
 rng=np.random.default_rng(26121500+100000*k+100*n+ratio)
 t,z=np.array(list(product([-1.,0.,1.],[-1.,1.]))).T
 x=np.stack([np.ones(6),t],1)
 f=sig(.9*t[:,None]+1.4*z[:,None]*np.array([1,-1]))
 p=sig(.9*t+1.4*z*(1 if not k else np.sign(t)))
 b=p[t==1].mean();truth=np.log(b/(1-b))
 L=rng.multinomial(n,np.ones(6)/6,B);Y=rng.binomial(L,p);L=L/n;Y=Y/n
 N=n*ratio;U=rng.multinomial(N,np.ones(6)/6,B)/N
 def cov(w,a,b,m):
  return (w@(a*b)-(w@a)*(w@b))*m/(m-1)
 def fit(r):
  H=np.array([[sum(cov(L,g*h,j*h,n)+r*cov(U,g*h,j*h,N) for h in x.T) for j in f.T] for g in f.T]).transpose(2,0,1)
  q=np.stack([sum((Y@(g*h*h)-(Y@h)*(L@(g*h)))*n/(n-1)+r*((U*imputed)@(g*h*h)-(U@(g*h))*((U*imputed)@h))*N/(N-1) for h in x.T) for g in f.T],1)
  return H,q
 def calc(w,mode=1):
  M=U if mode else L
  R=Y-L*w
  target=(R+U*w)@x if mode else Y@x
  def stats(b):
   s=sig(b@x.T)
   jac=np.einsum('bi,ij,ik->bjk',M*s*(1-s),x,x)
   return s,jac,target-(M*s)@x
  b=np.zeros((B,2))
  for _ in range(15):
   s,J,d=stats(b)
   if abs(d).max()<1e-12:break
   b+=np.linalg.solve(J,d[...,None])[...,0]
  assert abs(stats(b)[2]).max()<1e-10
  def variance(s,score_test=False):
   K=U*(w-s) if mode else 0*U
   D=R if mode else Y-L*s
   pred=w if mode else s
   V=Y*(1-2*pred)+L*pred**2
   def part(q,a,m):
    v=a@x
    return (np.einsum('bi,ij,ik->bjk',q,x,x)-v[:,:,None]*v[:,None,:])/(m-1)
   return (1-1/n if score_test else 1)*part(V,D,n)+(part(U*(w-s)**2,K,N) if mode else 0)
  row=np.linalg.inv(J)[:,1,:]
  se=np.sqrt(np.einsum('bi,bij,bj->b',row,variance(s),row))
  s,_,d=stats(np.tile([0,truth],(B,1)))
  accept=(abs(d)<=2.241402727604947*np.sqrt(np.diagonal(variance(s,True),axis1=1,axis2=2))).all(1)
  assert np.isfinite(se).all() and se.min()>0
  return np.array([b[:,1],3.919927969080108*se,abs(b[:,1]-truth)<=1.959963984540054*se,accept],float).T
 base=calc(0,0);pilot=np.zeros((B,2))
 for _ in range(10):
  s=sig(pilot@x.T);J=np.einsum('bi,ij,ik->bjk',L*s*(1-s),x,x)
  pilot+=np.linalg.solve(J,((Y-L*s)@x)[...,None])[...,0]
 assert abs(pilot[:,1]-base[:,0]).max()<1e-9
 imputed=sig(pilot@x.T)
 def globalfit(r):
  H,q=fit(r)
  c0=np.linalg.eigvalsh(sum(np.cov(f*h[:,None],rowvar=False,ddof=0) for h in x.T)).min()
  assert c0>0 and (1-1/n)*np.linalg.eigvalsh(H).min()>.01*c0
  return calc(np.linalg.solve(H,q[...,None])[...,0]@f.T)
 a,b=map(calc,f.T)
 results=[base,np.where((a[:,1]<=b[:,1])[:,None],a,b),calc(f.mean(1)),globalfit(0),globalfit(1/ratio)]
 np.savez_compressed(f'case{k}_{n}_{ratio}.npz',runs=np.array(results),truth=truth)
 for method,v in zip(['Labelled','PPI-best','PPI-mean','Global high','Global finite'],results):
  yield [k,n,ratio,truth,method,B,*v.mean(0),v[:,1].max(),v[:,1].std()/np.sqrt(B)]
if __name__=='__main__':
 with open('binary.csv','w') as file:
  w=csv.writer(file);w.writerow('design n ratio truth method trials estimate width coverage joint max mcse'.split())
  for k,n,r in product([0,1],[500,1000],[5,20]):
   w.writerows(run(n,r,k))
