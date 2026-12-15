exec(open('deep.py').read().split('\ncycle=0')[0])
partnerlib=ct.CDLL('./partners.so')
partnerlib.prepare()
ordinary=screen

def audit():
    result=empty(1).zero_()
    call(partnerlib.checkspin,len(space.edges),space.edges,space.det,coef,result)
    bits=space.det.cpu().numpy().view(np.uint64)
    unpaired=np.unpackbits((bits[:,:2]^bits[:,2:]).copy().view('u1'),axis=1).sum(1)/2
    log('S2',result.item()+unpaired@coef.cpu().numpy()**2)

def generate(space,coef,energy,target,cutoff,swap=0):
    matrix=basis.cpu().numpy()
    perms=np.stack([abs(matrix.T@op@matrix).argmax(0) for op in representations()])
    assert all(len(set(row))==108 for row in perms)
    perms=torch.as_tensor(perms.astype('i'),device=device)
    ranks=((space.occ.int()%128)>=15).sum(1)
    idx=torch.where(ranks==2)[0]
    idx=idx[coef[idx].abs().topk(30000).indices]
    size=2**27
    tags,table,amps,failed=empty(size,torch.int64).zero_(),empty((size,4),torch.int64),empty(size).zero_(),empty(1,torch.int32).zero_()
    selections=[]
    for mode in range(3):
        call(partnerlib.generate,len(coef),space.det,space.occ,perms,mode,size,tags,table,amps,failed,len(idx),space.det[idx],coef[idx],float(product_cut))
        assert not failed.item()
        selected=torch.where(amps>0)[0]
        log('cumulative partners',mode,len(selected))
    if len(selected)>14000000:
        selected=selected[amps[selected].topk(14000000).indices]
    new=table[selected]
    del table,tags,amps
    exact=[]
    for batch in new.split(1000000):
        cross=Space(torch.cat((space.det,batch)),len(coef),coef)
        exact.append((cross.residual,cross.diag[len(coef):]-ref-energy))
        del cross
    residual,gap=[torch.cat(items) for items in zip(*exact)]
    score=residual.square()/gap
    top=score.topk(min(len(new),target-len(coef)))
    log('partners best',top.values[:5].tolist(),'above 1.9e-8',int((score>1.9e-8).sum()))
    return torch.cat((space.det,new[top.indices])),torch.cat((coef,(-residual/gap)[top.indices]))

def shell(width):
    global basis,coef,energy,breadth
    from scipy.optimize import linear_sum_assignment
    gamma=space.gradient(coef,energy,True).cpu().numpy()
    block=np.argsort(gamma.diagonal()[15:])[:width]+15
    sub=gamma[np.ix_(block,block)]
    roots,rotation=np.linalg.eigh(sub)
    rows,cols=linear_sum_assignment(-abs(rotation))
    rotation=rotation[:,cols]*np.sign(rotation[rows,cols])
    trial=basis.clone()
    trial[:,block]=basis[:,block]@torch.as_tensor(rotation,device=device)
    log('split NO shell',width,block,roots,'shift',(trial-basis).norm().item())
    basis=trial
    update_integrals()
    coef,energy=space.solve(coef,1e-9)
    breadth=6000000
    resize(1800000,1.55e-5)
    resize(1000000)
    projected_swaps_unpaired(1.55e-5,20000)
    optimize(24,1e-9)
    log('shell relaxed',width,energy*1000)

audit()
standard=globals()['expand']
exec('def expand'+open('solve.py').read().split('def expand')[1].split('def save')[0])
original=expand
cycle=0
while time.time()<deadline:
    if cycle and json.load(open('out/NEW_BEST.json'))['ec_mEh']<energy*1000-1e-7:
        del space
        restore()
    if cycle%6==0:
        expand=generate
        product_cut=2.5e-5
    elif cycle%6==2:
        expand=original
        shell([6,12,18,24,30][cycle//6%5])
    else:
        expand=ordinary
        threshold,initial_shards=[(8e-6,8),(5.5e-6,8),(6.5e-6,8)][cycle%3]
    exchange(cycle)
    checkpoint()
    optimize(18,1e-10)
    cycle+=1
