"""Outward-rounded fixed-point certificate for the logistic midpoint inequalities.
All inputs are rational. exp(y) for |y| <= 8 uses degree 60 with error
< 3000*8**61/61! < 10**(-24)."""
from math import factorial, isqrt
M=10**22
assert 3000*8**61*10**24 < factorial(61)
def divup(x,y):return -(-x//y)
def exp_bounds(a):
 assert 0<=a<=8*M
 l=h=M
 for k in range(60,0,-1):
  l=M+l*a//(M*k)
  h=M+divup(h*a,M*k)
 return l-1,h+1
def sig(a):
 l,h=exp_bounds(abs(a))
 low=M*M//(M+h);high=divup(M*M,M+l)
 return (low,high) if a<0 else (M-high,M-low)
def values(i,n):
 d=2*n;v=2*i+1
 sl,sh=sig(8*M*v//d)[0],sig(divup(8*M*v,d))[1]
 pl,ph=sig(423225*M*v//(10**6*d))[0],sig(divup(423225*M*v,10**6*d))[1]
 for lo,hi in [(M,M),(2*sl-M,2*sh-M)]:
  l,h=0,0
  for a,b in [(lo,hi),(-hi,-lo)]:
   l+=sig(7*M*v//(10*d)+3*a//2)[0]
   h+=sig(divup(7*M*v,10*d)+divup(3*b,2))[1]
  yield v*(l-2*ph)//(2*d),divup(v*(h-2*pl),2*d)
n=32768
p,q=zip(*(list(values(i,n)) for i in range(n)))
for j,arr in enumerate([p,q]):
 lo=sum(l for l,h in arr);hi=sum(h for l,h in arr)
 l2=sum(min(l*l,h*h) if l*h>0 else 0 for l,h in arr)
 h2=sum(max(l*l,h*h) for l,h in arr)
 low=isqrt(n*l2-max(lo**2,hi**2))
 high=isqrt(n*h2-(min(lo**2,hi**2) if lo*hi>0 else 0))+1
 if j==0:
  assert max(abs(lo),abs(hi))*10**8<4*n*M and high*10**6<243*n*M
 else:assert low*10**6>421*n*M
 print(j,lo/(n*M),hi/(n*M),low/(n*M),high/(n*M))
