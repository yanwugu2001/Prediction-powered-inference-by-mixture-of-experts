from fractions import Fraction as F
import csv
square=[(-1,-1),(1,-1),(1,1),(-1,1)]
def clip(poly,a,b,c):
 out=[]
 for p,q in zip(poly,poly[1:]+poly[:1]):
  v,w=[a*x+b*y+c for x,y in (p,q)]
  if v<=0:out.append(p)
  if (v>0)!=(w>0):out.append(tuple(x+(y-x)*F(v,v-w) for x,y in zip(p,q)))
 return out
def stats(poly):
 area=moment=0
 for (x,y),(s,t) in zip(poly,poly[1:]+poly[:1]):
  d=x*t-y*s
  area+=F(d,2)
  moment+=F(d,6)*(x+y+s+t)
 return area,moment
def risk(w,r):
 poly=clip(square,4+16*w,20-16*w,6*w-3)
 p=stats(poly)[0]/4
 lower=stats(clip(poly,2,2,1))[0]
 mid,m=stats(clip(clip(poly,-2,-2,-1),2,2,-1))
 return F(1,4)+(1+F(1,r))*p*(1-p)-2*((lower+mid/2-m)/4-p/2)
with open('gap.csv','w') as f:
 out=csv.writer(f);out.writerow(['N/n','weight','risk','gap','exact_gap','n_gap_squared'])
 for r in (1,5,10,20,50):
  rows=sorted([(risk(F(i,20),r),str(F(i,20))) for i in range(21)]+[(F(1,4),'off')])
  for v,w in rows:
   d=v-rows[0][0]
   out.writerow([r,w,float(v),float(d),d,float(400*d*d)])
  print(r,rows[:3],float(rows[1][0]-rows[0][0]))
