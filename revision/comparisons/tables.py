import csv
from pathlib import Path
def rows(f):return list(csv.DictReader(open(f+'.csv')))
def save(f,l):
    Path(f+'.tex').write_text('\n'.join(l)+'\n')
def line(*x):return ' & '.join(str(i) for i in x)+r' \\'
def fmt(x):return ('%.3f'%float(x)).lstrip('0')
d={}
for r in rows('named')+rows('full_sample_gated_results'):
    key=r['task'],r['scenario'],int(r['N'])//int(r['n'])
    d.setdefault(key,{})[r['method']]=r
assert len(d)==12
def name(k):
    t,s,r=k
    return {'mean':'Mean','linear slope':'Linear','logistic slope':'Logistic'}[t],s.title().replace('Homogeneous','Homog.')+' ('+str(r)+')'
gate='Full-sample gated MOE-PPI'
main=[];extra=[];sens=[]
for col,title in [('width','Mean width'),('coverage','Coverage')]:
    main+=[r'\midrule\multicolumn{8}{l}{\emph{'+title+r'}}\\']
    for k,v in d.items():
        a=['Labelled','PPI++','SADA','MultiPPI','Global',gate]
        main.append(line(*name(k),*[fmt(v[m][col]) if m in v else '--' for m in a]))
for k,v in d.items():
    def pair(m):return fmt(v[m]['coverage'])+' / '+fmt(v[m]['width'])
    extra.append(line(*name(k),*[pair(m) for m in ['PPI-best','PPI-mean','Split gated MOE-PPI',gate]]))
    if 'SADA sensitivity' in v:
        sens.append(line(*name(k),fmt(v['SADA']['median']),fmt(v['SADA']['width']),pair('SADA sensitivity'),pair(gate)))
save('mainrows',main);save('extrarows',extra);save('sensrows',sens)
save('affinerows',[line(r['p'],r['n'],r['k'],*[fmt(r[j]) for j in ['SADA','interactions','matched','gate','oracle']]) for r in rows('affine')])
save('qrows',[line('Shift' if i<3 else 'Mixture',r['ratio'],fmt(r['labcov']),fmt(r['lablen']),fmt(r['cov']),fmt(r['length']),fmt(r['disconnected'])) for i,r in enumerate(rows('quantiles'))])
save('qcomprows',[line(r['ratio'],*[fmt(r[z+'cov'])+' / '+fmt(r[z+'len']) for z in ['best','multi','pooled']],fmt(a['cov'])+' / '+fmt(a['length'])) for r,a in zip(rows('qcompare'),rows('quantiles')[3:])])
save('checks',[line('Slope' if r['task']=='1' else 'Mean',r['design'].title(),r['n'],fmt(r['coverage']),'%.4f'%float(r['bias']),'%.4f'%float(r['sd']),'%.4f'%float(r['rmsse']),fmt(r['ratio'])) for r in rows('gate_check')])
