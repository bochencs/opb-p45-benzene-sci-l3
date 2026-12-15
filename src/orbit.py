exec(open('shell.py').read().split('\ncycle=0')[0])
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

def intertwiners(matrix):
    overlaps=np.stack([matrix.T@op@matrix for op in representations()])
    action=np.zeros_like(overlaps)
    for op,perm in zip(overlaps,action):
        rows,cols=linear_sum_assignment(-abs(op))
        perm[rows,cols]=np.sign(op[rows,cols])
    parity=np.ones(114)
    parity[[14*atom+idx for atom in range(6) for idx in [5,8,10,12]]+[84+5*atom+4 for atom in range(6)]]=-1
    aos=np.load('files/mo_coeff.npy')[:,6:]@matrix
    plane=np.sign(np.diag(aos.T@np.load('files/ovlp.npy')@(parity[:,None]*aos)))
    return action,plane

def perturb(trial):
    global basis,energy,coef,breadth,expand
    matrix=basis.cpu().numpy()
    action,plane=intertwiners(matrix)
    density=space.gradient(coef,energy,True).cpu().numpy()
    if trial%3==0:
        block=np.array([37,47,65,38,43,56])
    else:
        levels=np.diag(density)
        orbits=sorted(set(tuple(sorted(set(row.tolist()))) for row in abs(action).argmax(1).T[15:]),key=lambda orbit: levels[list(orbit)].mean())
        anchor=orbits[rng.integers(min(9,len(orbits)))]
        peers=[orbit for orbit in orbits if orbit!=anchor and plane[orbit[0]]==plane[anchor[0]]]
        block=np.array(anchor+peers[rng.integers(min(6,len(peers)))])
    local=action[:,block][:,:,block]
    random=rng.normal(size=(len(block),len(block)))
    skew=(local@(random-random.T)@local.transpose(0,2,1)).mean(0)
    if np.linalg.norm(skew)<1e-7:
        return False
    angle=[.38,.075,.16,.82,.035,.24,1.22,.12,.055][trial%9]
    rotation=expm(skew*angle/np.linalg.norm(skew,2))
    matrix[:,block]=matrix[:,block]@rotation
    log('D3 shell trial',trial,block,'angle',angle,'commutator',np.linalg.norm(local@rotation-rotation@local))
    basis=torch.as_tensor(matrix,device=device)
    update_integrals()
    coef,energy=space.solve(coef,1e-9)
    expand=original
    breadth=6500000
    resize(1750000,1.58e-5)
    resize(1000000)
    projected_swaps_unpaired(1.54e-5,20000)
    optimize(21,1e-9)
    log('regrown D3',trial,energy*1000)
    return True

trial=0
cycle=0
while time.time()<deadline:
    if cycle and json.load(open('out/NEW_BEST.json'))['ec_mEh']<energy*1000-1e-7:
        del space
        restore()
    if cycle%3==0:
        baseline=energy
        changed=perturb(trial)
        trial+=1
        if changed and energy>baseline+2e-5:
            cycle+=1
            continue
    if cycle%6==1:
        product_cut=1.15e-5
        expand=generate
    else:
        expand=ordinary
        threshold,initial_shards=[(6e-6,8),(8e-6,8),(5e-6,16),(7e-6,8)][cycle%4]
    exchange(cycle)
    checkpoint()
    optimize(20,1e-10)
    cycle+=1
