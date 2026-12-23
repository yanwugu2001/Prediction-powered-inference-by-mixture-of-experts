from qcompare import *
def paired(job):
    seed,r=job
    return np.column_stack([compare((seed,400,400*r)),run((seed,125,'two_expert_mix',400,400*r))])
if __name__=='__main__':
 with ProcessPoolExecutor(7) as pool,open('ratios.csv','w') as f:
    w=csv.writer(f);w.writerow('ratio method coverage mean_length coverage_mcse length_mcse length_minus_moe paired_mcse'.split())
    for r,i in [(5,4),(10,6),(20,5),(50,7)]:
        a=np.vstack(list(pool.map(paired,[(20261299+i*100+j,r) for j in range(8)])))
        np.savetxt('q'+str(r)+'.csv',a,delimiter=',')
        for k,name in enumerate(['PPI-best','MultiPPI-CDF','SADA-CDF','Labelled','MOE-PPI']):
            c,l=a[:,2*k:2*k+2].T
            d=l-a[:,9]
            w.writerow([r,name,c.mean(),l.mean(),c.std(ddof=1)/np.sqrt(1000),l.std(ddof=1)/np.sqrt(1000),d.mean(),d.std(ddof=1)/np.sqrt(1000)])
        f.flush()
        print(r,a.mean(0)[:10],np.mean(a[:,13]>1),flush=True)
