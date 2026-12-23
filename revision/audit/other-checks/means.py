from named import *
for i,(sc,m) in enumerate([('smooth',2000),('sharp',2000),('homogeneous',2000),('shared',400),('shared',2000),('shared',8000),('smooth',4000),('homogeneous',4000)]):
 binary=i>=6;n=800 if binary else 400
 for w in range(8):
    rng=np.random.default_rng(20261219+(i+4*binary)*100+w)
    for j in range(250):
        x,y,f=draw(rng,n,sc,binary);z,_,h=draw(rng,m,sc,binary)
        num=w*250+j
        if num%100==0:file=open('case%d_%d.bin'%(i,num//100),'wb')
        np.column_stack([np.r_[x[:,1],z[:,1]],np.r_[y,np.zeros(m)],np.vstack([f,h])]).tofile(file)
        if num%100==99:file.close()
