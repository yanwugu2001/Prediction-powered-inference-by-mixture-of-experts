from full_sample_gated_simulation import *
for i,sc in enumerate(['smooth','sharp','homogeneous','shared']):
 for w in range(8):
    rng=np.random.default_rng(20261219+(6+i)*100+w)
    for j in range(250):
        x,y,f=draw(rng,400,sc);z,_,h=draw(rng,2000,sc)
        num=w*250+j
        if num%100==0:file=open(sc+str(num//100)+'.bin','wb')
        np.column_stack([np.r_[x[:,1],z[:,1]],np.r_[y,np.zeros(2000)],np.vstack([f,h])]).tofile(file)
        if num%100==99:file.close()
