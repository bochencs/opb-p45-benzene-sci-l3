exec(compile(open('solve.py').read().split('\nbest = float')[0].replace('./engine.so','./transfer.so').replace('if worker == 4:', 'if True:'), 'solve.py', 'exec'))
from heal import project

def restore():
    global basis,space,energy,coef,best
    record=json.loads(Path('out/NEW_BEST.json').read_text())
    with np.load(record['path']) as data:
        basis=torch.as_tensor(data['U'],device=device)
        det=torch.as_tensor(np.hstack((data['alpha'],data['beta'])).view(np.int64),device=device)
        coef=torch.as_tensor(data['coef'],device=device)
    update_integrals()
    space=Space(det)
    coef,energy=space.solve(coef,1e-10)
    assert abs(energy*1000-record['ec_mEh'])<1e-6
    best=energy

def heal(seed):
    global basis,coef,energy,breadth
    basis=torch.as_tensor(project(basis.cpu().numpy(),seed),device=device)
    update_integrals()
    coef,energy=space.solve(coef,1e-9)
    breadth=5200000
    resize(1450000,1.6e-5)
    resize(1000000)
    projected_swaps_unpaired(1.55e-5,24000)
    optimize(24,1e-9)

def projected_swaps_unpaired(cutoff,budget):
    global worker
    saved=worker
    try:
        worker=4
        projected_swaps(cutoff,budget)
    finally:
        worker=saved

def exchange(cycle):
    global space,coef,energy,breadth
    breadth=[3200000,5500000,7600000][cycle%3]
    count=len(coef)
    det,guess=expand(space,coef,energy, count+420000, rng.uniform(1.43e-5,1.92e-5))
    del space
    pool=Space(det)
    pool.fill(one,two)
    guess[count:]=0
    active=torch.arange(len(det),device=device)<count
    budget=[12000,3500,950,240,60][cycle%5]
    strength=[1.25,0.85,1.6,1.05,0.5][cycle%5]
    for iteration in range(18):
        gap=(pool.diag-energy).clamp_min(.05)
        proposal=guess-(pool.product(guess)-energy*guess)/gap
        relax,bonus,mate=empty(len(det)),empty(len(det)),empty(len(det),torch.int32)
        call(lib.evaluate,len(det),pool.offset,pool.cols,pool.values,gap,proposal,active,relax,bonus,mate)
        if worker==4 and iteration%3==0:
            gains,donors=empty(len(det)),empty(len(det),torch.int32)
            call(lib.transfer,len(det),pool.offset,pool.cols,pool.values,gap,proposal,active,relax,gains,donors)
            values,rows=gains.topk(budget)
            rows=rows[values>1e-13]
            if len(rows):
                donors=donors[rows].long()
                order=donors.argsort(stable=True)
                keep=order[torch.cat((torch.ones(1,dtype=torch.bool,device=device),donors[order[1:]]!=donors[order[:-1]]))]
                trial=active.clone()
                trial[donors[keep]]=False
                trial[rows[keep]]=True
                mixed,value=pool.solve(proposal*trial,2e-9,30,trial)
                log('transfer',len(keep),1000*(value-energy))
                if value<energy-1e-13:
                    active,guess,energy=trial,mixed,value
                    continue
        score=proposal.square()*gap
        partner=mate.long()
        mutual=partner[partner]==torch.arange(len(det),device=device)
        sign=torch.where(active,-1.,1.)
        adjusted=score*(1+sign*strength*relax.clamp_max(.2))
        paired_score=(adjusted+adjusted[partner]+sign*(2*bonus+(score-score[partner]).abs()))*.5
        adjusted=torch.where(mutual,paired_score,adjusted)
        remove=adjusted.masked_fill(~active,torch.inf).topk(budget,largest=False)
        insert=adjusted.masked_fill(active,-torch.inf).topk(budget)
        size=int((insert.values>remove.values).sum())
        if not size:break
        trial=active.clone()
        trial[remove.indices[:size]]=False
        trial[insert.indices[:size]]=True
        mixed,value=pool.solve(proposal*trial,2e-9,30,trial)
        log('coupled',iteration,size,'delta',1000*(value-energy))
        if value<energy-1e-13:
            active,guess,energy=trial,mixed,value
        else:
            budget=size//3
            if budget<2:break
    det,coef=det[active],guess[active]
    del pool
    space=Space(det)
    coef,energy=space.solve(coef,1e-10)

h0,eri0=load('h1'),unpack()
mo_energy=load('mo_energy')[-108:]
deadline=float(Path('GO').read_text())
rng=np.random.default_rng(45000+worker)
restore()
cycle=0
while time.time()<deadline:
    if worker==4 and cycle%4==0 and json.loads(Path('out/NEW_BEST.json').read_text())['ec_mEh']<energy*1000-1e-6:
        del space
        restore()
    if worker==5 and cycle%12==0:
        if cycle:
            del space
            restore()
        heal(cycle//12)
    log('frontier',cycle,energy*1000)
    exchange(cycle)
    checkpoint()
    optimize(17,1e-9)
    cycle+=1
