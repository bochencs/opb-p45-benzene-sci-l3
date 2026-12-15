exec(open('frontier.py').read().split('\nh0,eri0=')[0])
from heal import representations

def study():
    matrix=basis.cpu().numpy()
    gamma=space.gradient(coef,energy,True)
    gradient,denom=space.gradient(coef,energy)
    space.fill(one,two)
    odd=[14*atom+idx for atom in range(6) for idx in [5,8,10,12]]+[84+5*atom+4 for atom in range(6)]
    coeff=np.load('files/mo_coeff.npy')[:,6:]@matrix
    reflected=coeff.copy()
    reflected[odd]*=-1
    parity=np.diag(coeff.T@np.load('files/ovlp.npy')@reflected)
    log('mirror',min(abs(parity)),sum(parity<0),'D3 overlaps', [round(abs(matrix.T@op@matrix).max(0).min(),8) for op in representations()])
    log('gamma trace',gamma.trace().item(),'NO',torch.linalg.eigvalsh(gamma).flip(0).cpu().numpy())
    for first,last in [(slice(15),slice(15)),(slice(15),slice(15,None)),(slice(15,None),slice(15,None))]:
        log('block',first,last,'gradient',gradient[first,last].norm().item(),'offdiag', (gamma-gamma.diag().diag())[first,last].norm().item())
    ranks=((space.occ.int()%128)>=15).sum(1)
    cost=coef.square()*(space.diag-energy)
    log('rank',ranks.bincount().tolist(),'boundary',cost.min().item(),'norm',ranks.bincount(weights=coef.square()).tolist())
    bits=space.det.cpu().numpy()
    keys=lambda array: np.ascontiguousarray(array).view('V32').ravel()
    swapped=np.isin(keys(bits[:,[2,3,0,1]]),keys(bits))
    log('missing spin inversions',sum(~swapped),'weight',np.sum(coef.cpu().numpy()[~swapped]**2))
    return gamma

def screen(space,coef,energy,target,cutoff,swap=0):
    order=coef.abs().argsort(descending=True)
    det,occ,coef=space.det[order],space.occ[order],coef[order]
    size=2**27
    ranks=heatbath()
    table=empty((size,4),torch.int64)
    tags,amps,failed=empty(size,torch.int64),empty(size),empty(1,torch.int32)
    parts=[]
    shard=0
    shards=initial_shards
    while shard<shards:
        tags.zero_();amps.zero_();failed.zero_()
        call(deep.selectci,len(det),len(det),det,occ,coef,one,two,ranks,float(threshold),size,tags,table,amps,failed,shard,shards-1)
        if failed.item():
            shards*=2
            assert shards<=256
            parts.clear();shard=0
            continue
        idx=torch.where(amps.abs()>1e-14)[0]
        if shard==0:log('shards',shards,'per shard',len(idx),'cut',threshold)
        idx=idx[amps[idx].abs().topk(min(len(idx),breadth*2//shards)).indices]
        parts.append((table[idx],amps[idx]))
        shard+=1
    del table,tags,amps,ranks
    new,residual=[torch.cat(items) for items in zip(*parts)]
    del parts
    diag=empty(len(new))
    call(lib.setup,len(new),new,empty((len(new),30),torch.uint8),one,two,diag,None)
    new=new[(residual.square()/(diag-ref-energy)).topk(min(len(new),breadth)).indices]
    exact=[]
    for batch in new.split(1000000):
        cross=Space(torch.cat((det,batch)),len(det),coef)
        exact.append((cross.residual,cross.diag[len(det):]-ref-energy))
        del cross
    residual,gap=[torch.cat(items) for items in zip(*exact)]
    score=residual.square()/gap
    top=score.topk(target-len(det))
    log('exterior PT2 screened mEh',score.sum().item()*1000,'top',top.values[[0,99,999,9999,-1]].tolist(),'residual max',residual.abs().max().item())
    elite=new[top.indices[:10000]].cpu().numpy().view(np.uint64)
    holes=np.unpackbits((elite[:,[0,2]]&32767).copy().view(np.uint8),axis=1).sum(1)
    log('top 10k ranks',np.bincount(30-holes.astype(int)).tolist())
    return torch.cat((det,new[top.indices])),torch.cat((coef,(-residual/gap)[top.indices]))

h0,eri0=load('h1'),unpack()
mo_energy=load('mo_energy')[-108:]
deadline=float(Path('GO').read_text())
rng=np.random.default_rng(45000+worker)
deep=ct.CDLL('./deep.so')
deep.prepare()
restore()
gamma=study()
expand=screen
exec(('def exchange'+open('frontier.py').read().split('def exchange')[1].split('\nh0,eri0=')[0]).replace('if worker==4 and','if').replace('count+420000','count+650000').replace('breadth=[3200000,5500000,7600000][cycle%3]','breadth=9000000'))
cycle=0
while time.time()<deadline:
    threshold,initial_shards=[(7e-6,8),(4e-6,32),(1.05e-5,4),(2.5e-6,64)][cycle%4]
    exchange(cycle)
    checkpoint()
    optimize(20,1e-10)
    cycle+=1
