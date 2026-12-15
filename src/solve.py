import ctypes as ct
import fcntl
import json
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch
from scipy.optimize import minimize

start = time.monotonic()
torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
worker = int(sys.argv[1])
assert worker in (4, 5)
torch.cuda.set_device(worker-4)
lib = ct.CDLL('./engine.so')
lib.prepare()
device = 'cuda'
ref = -230.721819131 + 91.16678433119546
folder = 'scratch/lane' + str(worker)
os.makedirs(folder, exist_ok=True)


def log(*args):
    print('%.2fs' % (time.monotonic()-start), *args, flush=True)


def call(fn, *args):
    return fn(*(ct.c_void_p(arg.data_ptr()) if torch.is_tensor(arg) else
                ct.c_double(arg) if isinstance(arg, float) else arg for arg in args))


def empty(shape, dtype=torch.float64):
    return torch.empty(shape, device=device, dtype=dtype)


def load(name):
    return torch.as_tensor(np.load('files/'+name+'.npy'), device=device)


def unpack():
    indices = torch.arange(108, device=device)
    high = torch.maximum(indices[:, None], indices)
    pair = high*(high+1)//2 + torch.minimum(indices[:, None], indices)
    packed = empty((5886, 5886))
    row, col = torch.tril_indices(5886, 5886, device=device)
    packed[row, col] = packed[col, row] = load('eri_s8')
    return packed[pair.reshape(-1)][:, pair.reshape(-1)].reshape([108]*4)


def rotate(tensor, mats):
    for mat in mats:
        tensor = (tensor.reshape(len(mat), -1).T @ mat).reshape(*tensor.shape[1:], mat.shape[1])
    return tensor


def polar(mat):
    left, _, right = torch.linalg.svd(mat)
    return left @ right


def optimize_blocks(initial, loss, steps):
    dim = len(initial)
    def objective(point):
        raw = torch.as_tensor(point, device=device).reshape(dim, dim).requires_grad_()
        change = torch.matrix_exp(raw-raw.T)
        value = loss(initial @ change)
        grad, = torch.autograd.grad(value, raw)
        return value.item(), grad.cpu().numpy().ravel()
    result = minimize(objective, np.zeros(dim*dim), jac=True, method='L-BFGS-B',
                      options={'maxiter': steps, 'maxcor': 14, 'ftol': 1e-13})
    raw = torch.as_tensor(result.x, device=device).reshape(dim, dim)
    log('localize', dim, result.nit, result.fun)
    return polar(initial @ torch.matrix_exp(raw-raw.T))


def initial_basis():
    eig, vec = torch.linalg.eigh(load('ovlp'))
    aos = ((vec*eig.sqrt()) @ vec.T) @ load('mo_coeff')[:, 6:]
    groups = torch.split(aos, [14]*6+[5]*6)
    charges = torch.stack([block.T @ block for block in groups])
    torch.manual_seed(450000 + worker)
    def localize(block, seed):
        operators = charges[:, block, block]
        def loss(mat):
            return -((mat.T @ operators @ mat).diagonal(dim1=1, dim2=2)**2).sum()
        return optimize_blocks(seed, loss, 180)
    occ = localize(slice(15), polar(torch.randn(15, 15, device=device)))
    energy = load('mo_energy')[-108:]
    gaps = energy[None, 15:] - energy[:15, None]
    doubles = eri0[:15, 15:, :15, 15:]/(gaps[:, :, None, None]+gaps).sqrt()
    virt = torch.eye(93, device=device)
    if worker == 4:
        amps = doubles/(gaps[:, :, None, None]+gaps).sqrt()
        density = torch.einsum('iajb,icjb->ac', amps, 2*amps-amps.transpose(1, 3))
        virt = torch.linalg.eigh(density)[1].flip(1)
        for first, end in [(0, 3), (3, 15), (15, 39), (39, 63), (63, 93)]:
            sub = virt[:, first:end].clone()
            operators = sub.T @ charges[:, 15:, 15:] @ sub
            virt[:, first:end] = sub @ optimize_blocks(torch.eye(end-first, device=device),
                lambda mat: -(mat.T @ operators @ mat).diagonal(dim1=1, dim2=2).square().sum(), 90)
    else:
        virt = localize(slice(15, None), virt)
    if worker == 5:
        odd = [14*atom+idx for atom in range(6) for idx in [5, 8, 10, 12]]+[84+5*atom+4 for atom in range(6)]
        projected = aos[odd, :15]
        spectrum, parity = torch.linalg.eigh(projected.T @ projected)
        log('mirror spectrum', spectrum.tolist())
        assert spectrum[11] < 1e-5 and spectrum[12] > 0.99999
        for first, end in [(0, 12), (12, 15)]:
            sub = parity[:, first:end].clone()
            operators = sub.T @ charges[:, :15, :15] @ sub
            seed = polar(torch.randn(end-first, end-first, device=device))
            parity[:, first:end] = sub @ optimize_blocks(seed,
                lambda mat: -(mat.T @ operators @ mat).diagonal(dim1=1, dim2=2).square().sum(), 120)
        occ = parity
        bonds = [(0, 2), (5, 1), (3, 4)]
        pi = occ[:, 12:]
        projected = torch.stack([aos[14*left+5, :15]+aos[14*right+5, :15] for left,right in bonds])
        occ[:, 12:] = pi @ polar((projected @ pi).T)
        odd_weight = (aos[odd, :15] @ occ).square().sum(0)
        log('occupied out-of-plane weights', odd_weight.tolist())
    initial = torch.block_diag(occ, virt)
    for scale in [0.006, 0.002, 0.00065, 0.00025]:
        def concentration(mat):
            occupied = occ if worker == 5 else mat[:15, :15]
            virtual = mat[15:, 15:]
            direct = rotate(doubles, [occupied, virtual]*2)
            exchange = direct-direct.transpose(1, 3)
            return scale**2*(torch.log1p((direct/scale)**2).sum()+0.5*torch.log1p((exchange/scale)**2).sum())*1000
        initial = optimize_blocks(initial, concentration, 130)
    return initial


class Space:
    def __init__(self, det, core=0, amplitudes=None):
        self.det = det.contiguous()
        count = len(det)
        self.occ = empty((count, 30), torch.uint8)
        self.edges = None if core else empty((max(2000000, min(1980000000, count*560)), 2), torch.int32)
        self.residual = empty(count-core).zero_() if core else None
        if core:
            accumulated = np.zeros(count-core)
        self.diag = empty(count)
        used = empty(1, torch.int32).zero_()
        for base, per in [(0, 30), (30, 105), (135, 105), (240, 225)]:
            if base == 0:
                call(lib.setup, count, self.det, self.occ, one, two, self.diag, None)
            total = count*per
            keys = empty(total, torch.int64)
            call(lib.makekeys, total, per, base, self.det, self.occ, keys)
            sorted_keys, order = keys.sort()
            del keys
            call(lib.graph, total, per, base, self.det, self.occ, sorted_keys, order, self.edges, used,
                 0 if core else len(self.edges), core, one, two, amplitudes, self.residual)
            del sorted_keys, order
            if core:
                accumulated += self.residual.cpu().numpy()
                self.residual.zero_()
        if core:
            self.residual = torch.as_tensor(accumulated, device=device)
            return
        size = used.item()
        log('graph', count, 'pairs', size)
        assert 0 <= size <= len(self.edges)
        self.edges = self.edges[:size]
        degree = empty(count+1, torch.int32).zero_()
        call(lib.degree, size, self.edges, degree[1:])
        self.offset = degree.cumsum(0, dtype=torch.int32)
        self.cols = empty(2*size, torch.int32)
        self.values = empty(2*size)

    def fill(self, first, second, coef=None):
        call(lib.setup, len(self.det), self.det, self.occ, first, second, self.diag, coef)
        call(lib.fill, len(self.edges), self.edges, self.det, self.occ, first, second,
             self.offset.clone(), self.cols, self.values, coef)
        if coef is None:
            self.diag.sub_(ref)

    def product(self, vec):
        out = empty(len(vec))
        call(lib.spmv, len(vec), self.offset, self.cols, self.values, self.diag, vec, out)
        return out

    def solve(self, coef, tol, limit=55, mask=None):
        if mask is None:
            self.fill(one, two)
        count = len(coef)
        vectors, products = empty((22, count)), empty((22, count))
        trial = coef/coef.norm()
        size = 0
        for iteration in range(limit):
            vectors[size] = trial
            products[size] = self.product(trial)
            if mask is not None:
                products[size].mul_(mask)
            size += 1
            basis, images = vectors[:size], products[:size]
            reduced = (basis @ images.T).cpu().numpy()
            roots, mixing = np.linalg.eigh(reduced)
            energy = float(roots[0])
            mix = torch.as_tensor(mixing[:, 0], device=device)
            coef = mix @ basis
            resid = mix @ images-energy*coef
            error = resid.norm().item()
            if error < tol or iteration+1 == limit:
                break
            if size == 22:
                trial = coef/coef.norm()
                size = 0
                continue
            trial = resid/(self.diag-energy).clamp_min(0.08)
            for repeat in range(2):
                trial = trial-(basis @ trial) @ basis
            trial /= trial.norm()
        coef = coef/coef.norm()
        energy = torch.dot(coef, self.product(coef)).item()
        log('n', count, 'Ec %.12f mEh' % (1000*energy), 'Davidson', iteration+1, 'res %.2e' % error)
        assert np.isfinite(energy)
        return coef, energy

    def gradient(self, coef, energy, density_only=False):
        gamma, density = torch.zeros_like(one), torch.zeros_like(two)
        self.fill(gamma, density, coef)
        gamma = (gamma+gamma.T)*0.5
        if density_only:
            return gamma
        density = (density+density.transpose(0, 1))*0.5
        density = (density+density.transpose(2, 3))*0.5
        density = (density+density.permute(2, 3, 0, 1))*0.5
        fock = 2*one @ gamma + 4*two.flatten(1) @ density.flatten(1).T
        check = (one*gamma).sum()+(two*density).sum()-ref
        log('RDM error', check.item()-energy)
        assert abs(check.item()-energy) < 1e-8
        grad = fock-fock.T
        pop = gamma.diag()
        eps = (basis.square()*mo_energy[:, None]).sum(0)
        denom = 2*(pop[:, None]-pop)*(eps-eps[:, None])
        weight = torch.minimum(pop, 2-pop).clamp_min(0)
        denom = denom.clamp_min(0)+1.3*(weight[:, None]+weight)+0.00015
        return grad, denom


def update_integrals():
    global one, two
    one = (basis.T @ h0 @ basis).contiguous()
    two = rotate(eri0, [basis]*4).contiguous()


def heatbath():
    result = empty((2, 108, 108, 11664), torch.int32)
    for kind in range(2):
        for first in range(0, 108, 12):
            block = two[first:first+12].transpose(1, 2)
            if kind:
                block = block-block.transpose(2, 3)
            result[kind, first:first+12] = block.flatten(2).abs().argsort(descending=True)
    return result


def paired(det, coef, scores, target):
    if worker == 4:
        idx = scores.topk(min(target, len(scores))).indices
        return det[idx], coef[idx]
    left, right = det[:, :2], det[:, 2:]
    equal = (left == right).all(1)
    keep = (left[:, 0] < right[:, 0]) | ((left[:, 0] == right[:, 0]) & (left[:, 1] <= right[:, 1]))
    idx = torch.where(keep)[0]
    idx = idx[scores[idx].topk(min(len(idx), target)).indices]
    idx = idx[(2-equal[idx].long()).cumsum(0) <= target]
    extra = idx[~equal[idx]]
    selected = torch.cat((det[idx], torch.cat((right[extra], left[extra]), 1)))
    amps = torch.cat((coef[idx], coef[extra]))
    order = amps.abs().argsort(descending=True)
    return selected[order], amps[order]


def expand(space, coef, energy, target, cutoff, swap=0):
    order = coef.abs().argsort(descending=True)
    det, occ, coef = space.det[order], space.occ[order], coef[order]
    size = 2**(24 if target <= 100000 else 26 if target <= 600000 else 27)
    table = empty((size, 4), torch.int64)
    tags, amps, failed = empty(size, torch.int64), empty(size), empty(1, torch.int32)
    ranks = heatbath()
    for attempt in range(16):
        tags.zero_(); amps.zero_(); failed.zero_()
        call(lib.selectci, len(det), min(len(det), 1800000), det, occ, coef, one, two, ranks,
             float(cutoff), size, tags, table, amps, failed)
        if not failed.item():
            break
        cutoff *= 1.5
    else:
        raise RuntimeError('candidate overflow')
    del tags, ranks
    candidates = torch.where(amps.abs() > 1e-14)[0]
    log('external', len(candidates), 'threshold %.3g' % cutoff)
    if len(candidates) > 8*target:
        candidates = candidates[amps[candidates].abs().topk(8*target).indices]
    new, residual = table[candidates], amps[candidates]
    del amps, table
    diag = empty(len(new))
    call(lib.setup, len(new), new, empty((len(new), 30), torch.uint8), one, two, diag, None)
    gap = (diag-ref-energy).clamp_min(0.05)
    score = residual.square()/gap
    add = swap or target-len(det)
    left, right = new[:, :2], new[:, 2:]
    canonical = torch.where((left[:, 0]<right[:, 0]) | ((left[:, 0]==right[:, 0]) & (left[:, 1]<=right[:, 1])))[0]
    if worker == 4:
        canonical = torch.arange(len(new), device=device)
    shortlist = max(2400000 if swap else 0, int(add*3.0), breadth)
    new = new[canonical[score[canonical].topk(min(len(canonical), shortlist)).indices]]
    exact = []
    for batch in new.cpu().split(1200000):
        batch = batch.to(device)
        combined = torch.cat((det, batch))
        cross = Space(combined, len(det), coef)
        if len(det) == 1:
            test = Space(combined)
            test.fill(one, two)
            expected = test.product(torch.cat((coef, empty(len(batch)).zero_())))[len(det):]
            err = (expected-cross.residual).abs().max().item()
            log('residual error', err)
            assert err < 1e-11
        exact.append((cross.residual, cross.diag[len(det):]-ref-energy))
        del cross
    residual, gap = [torch.cat(parts) for parts in zip(*exact)]
    assert gap.min() > 0
    log('exact exterior', len(new), 'requested', add)
    fresh, guess = paired(new, -residual/gap, residual.square()/gap, add)
    if swap:
        cost = coef.square()*(space.diag[order]-energy)/(1-coef.square()).clamp_min(1e-10)
        det, coef = paired(det, coef, cost, target-len(fresh))
    return torch.cat((det, fresh)), torch.cat((coef, guess))


def save(det, coef, name):
    host = det.cpu().contiguous()
    assert call(lib.validate, len(host), host) == 0
    bits = host.numpy().view(np.uint64)
    mat = basis.cpu().numpy()
    assert np.max(abs(mat.T @ mat-np.eye(108))) < 1e-9
    np.savez(folder+'/writing.npz', U=mat, alpha=bits[:, :2].copy(), beta=bits[:, 2:].copy(), coef=coef.cpu().numpy())
    os.replace(folder+'/writing.npz', folder+'/'+name+'.npz')


def optimize(steps, tolerance):
    global basis, coef, energy
    history = []
    previous = None
    for iteration in range(steps):
        grad, denom = space.gradient(coef, energy)
        if previous is not None:
            half = torch.matrix_exp(0.5*change)
            def transport(vector):
                return half.T @ vector @ half
            history = [(transport(shift), transport(delta), rho) for shift, delta, rho in history]
            diff = grad-transport(previous)
            curvature = (change*diff).sum()
            if curvature > 1e-15:
                history.append((change, diff, 1/curvature))
                history = history[-14:]
        previous = grad
        direction = grad.clone()
        factors = []
        for shift, diff, rho in reversed(history):
            factor = rho*(shift*direction).sum()
            factors.append(factor)
            direction -= factor*diff
        direction /= denom
        for (shift, diff, rho), factor in zip(history, reversed(factors)):
            direction += shift*(factor-rho*(diff*direction).sum())
        direction = (direction-direction.T)*0.5
        direction /= max(1., direction.norm().item()/0.55)
        origin = basis
        scale = 1.0
        for attempt in range(7):
            change = -scale*direction
            basis = origin @ torch.matrix_exp(change)
            update_integrals()
            new_coef, new_energy = space.solve(coef, tolerance, 25)
            if new_energy < energy+0.00005*(grad*change).sum().item():
                break
            scale *= 0.4
        else:
            basis = origin
            update_integrals()
            space.fill(one, two)
            break
        gain = energy-new_energy
        coef, energy = new_coef, new_energy
        log('OO', iteration, 'step', scale, 'gain %.7g mEh' % (gain*1000), 'ov norm', basis[:15, 15:].norm().item())
        if gain < 2e-10:
            break
    checkpoint()


def resize(target, cutoff=0.00003, tolerance=1e-9, swap=0):
    global space, coef, energy, det
    if swap or target > len(space.det):
        det, coef = expand(space, coef, energy, target, cutoff, swap)
    else:
        cost = coef.square()*(space.diag-energy)/(1-coef.square()).clamp_min(1e-10)
        det, coef = paired(space.det, coef, cost, target)
    del space
    if len(det) > 1100000:
        torch.cuda.empty_cache()
    space = Space(det)
    coef, energy = space.solve(coef, tolerance)


def checkpoint():
    global best
    if len(space.det) > 1000000 or energy >= best:
        return
    best = energy
    with open('scratch/lowest', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock.seek(0)
        previous = lock.read().strip()
        if previous and float(previous) <= energy:
            return
        lock.seek(0)
        lock.truncate()
        lock.write(str(energy))
    name = f'{time.time_ns()}-{worker}'
    save(space.det, coef, name)
    pending = Path(folder)/name
    pending.mkdir()
    os.replace(str(pending)+'.npz', pending/'wavefunction.npz')
    (pending/'estimate.json').write_text(json.dumps(dict(worker=worker, estimate=energy*1000)))
    pending.rename(Path('queue')/name)
    log('queued', name, 1000*energy)


def projected_swaps(cutoff, budget):
    global space, coef, energy
    count = len(coef)
    det, guess = expand(space, coef, energy, count+240000, cutoff)
    del space
    pool = Space(det)
    pool.fill(one, two)
    guess[count:] = 0
    active = torch.arange(len(det), device=device) < count
    if worker == 5:
        bits = det.cpu().numpy()
        direct = bits.view('V32').ravel().argsort()
        reverse = np.ascontiguousarray(bits[:, [2, 3, 0, 1]]).view('V32').ravel().argsort()
        assert np.array_equal(bits[direct, :2], bits[reverse, 2:])
        mapping = np.empty(len(det), dtype=np.int64)
        mapping[direct] = reverse
        partner = torch.as_tensor(mapping, device=device)
    for iteration in range(12):
        gap = (pool.diag-energy).clamp_min(0.05)
        proposal = guess-(pool.product(guess)-energy*guess)/gap
        score = proposal.square()*gap
        if worker == 5:
            score = (score+score[partner])*0.5
        limit = min(budget, len(det)-count)
        remove = score.masked_fill(~active, torch.inf).topk(limit, largest=False)
        insert = score.masked_fill(active, -torch.inf).topk(limit)
        size = (insert.values > remove.values).sum().item()
        if not size:
            break
        trial = active.clone()
        trial[remove.indices[:size]] = False
        trial[insert.indices[:size]] = True
        if worker == 5:
            trial = torch.where(trial == trial[partner], trial, active)
            if trial.sum().item() > 1000000:
                budget = max(2, size-1)
                continue
        mixed, value = pool.solve(proposal*trial, 2e-8, 25, trial)
        log('projected', iteration, size, 1000*(value-energy))
        if value < energy:
            active, guess, energy = trial, mixed, value
            count = int(active.sum())
        else:
            budget = size//3
            if budget < 2:
                break
    det, coef = det[active], guess[active]
    del pool
    space = Space(det)
    coef, energy = space.solve(coef, 1e-9)


def campaign():
    global space, coef, basis, energy, breadth
    cycle = 0
    misses = 0
    while time.time() < deadline:
        old = space.det, coef, basis, energy
        cutoff = np.random.default_rng(45000+cycle).uniform(1.42e-5, 2.15e-5)
        breadth = [2400000, 3600000, 6000000, 7200000][cycle%4]
        log('cycle', cycle, 'misses', misses)
        if cycle % 10 == 9:
            torch.manual_seed(4500000+cycle+worker)
            kick = torch.randn((93, 93), device=device)
            kick = (kick-kick.T)*(0.0002*(1+cycle%7))
            basis = basis @ torch.block_diag(torch.eye(15, device=device), torch.matrix_exp(kick))
            update_integrals()
            coef, energy = space.solve(coef, 1e-9)
        if cycle % 5 == 3:
            for target in (1450000, 1150000, 1000000):
                resize(target, cutoff)
                if target > 1000000:
                    optimize(4, 1e-8)
        elif cycle % 5 == 4:
            swaps = max(64, int(12000*0.75**min(20, cycle//5+misses)))
            resize(1000000, cutoff, swap=swaps)
        else:
            projected_swaps(cutoff, [24000, 4000, 512][cycle%5])
        optimize(28 if cycle%10 == 9 else 15 if misses < 3 else 6, 1e-9)
        if energy < old[-1]:
            misses = 0
            log('accepted mEh', 1000*(energy-old[-1]))
        else:
            misses += 1
            log('rejected mEh', 1000*(energy-old[-1]))
            det, coef, basis, energy = old
            del space
            update_integrals()
            space = Space(det)
            space.fill(one, two)
        cycle += 1
    coef, energy = space.solve(coef, 1e-10, 90)
    checkpoint()


best = float('inf')
breadth = 0
h0, eri0 = load('h1'), unpack()
mo_energy = load('mo_energy')[-108:]
if len(sys.argv) == 3 and sys.argv[2] == 'continue':
    source = Path(folder)/'continuation'
    best = json.loads((source/'estimate.json').read_text())['estimate']/1000
    with np.load(source/'wavefunction.npz') as state:
        basis = torch.as_tensor(state['U'], device=device)
        det = torch.as_tensor(np.hstack((state['alpha'], state['beta'])).view(np.int64), device=device)
        coef = torch.as_tensor(state['coef'], device=device)
    update_integrals()
    space = Space(det)
    coef, energy = space.solve(coef, 1e-9)
    assert abs(energy-best) < 1e-9
else:
    basis = initial_basis()
    update_integrals()
    space = Space(torch.tensor([[32767, 0, 32767, 0]], device=device))
    coef, energy = space.solve(empty(1).fill_(1), 1e-9)
    assert abs(energy+ref-91.16678433119546+230.72181914255975) < 1e-9
    for target, cutoff in [(12000, 0.00015), (50000, 0.00008), (180000, 5e-5), (480000, 3.5e-5), (1000000, 2.3e-5)]:
        resize(target, cutoff)
        if target == 12000:
            checkpoint()
        else:
            optimize(14, 1e-8)
log('calibrated', 1000*energy)
while not Path('GO').exists():
    if time.monotonic()-start > 1800:
        sys.exit('No launch authorization')
    time.sleep(2)
deadline = float(Path('GO').read_text())
campaign()
log('finished', best)
