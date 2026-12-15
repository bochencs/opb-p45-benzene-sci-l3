import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

data = Path('files')
info = json.loads((data/'info.json').read_text())
for name, digest in info['sha256'].items():
    assert hashlib.sha256((data/name).read_bytes()).hexdigest() == digest, name
    print(name, digest, flush=True)
eri = np.load(data/'eri_s8.npy')
one = np.load(data/'h1.npy')


def pair(first, second):
    high = max(first, second)
    return high*(high+1)//2 + min(first, second)


def integral(first, second, third, fourth):
    return eri[pair(pair(first, second), pair(third, fourth))]


def diagonal(occ):
    return info['E_core'] + 2*sum(one[idx, idx] for idx in occ) + sum(
        2*integral(row, row, col, col)-integral(row, col, col, row) for row in occ for col in occ)


hf = diagonal(range(15))
assert abs(hf-info['E_HF_this_basis']) < 1e-10
coupling = integral(14, 15, 14, 15)
matrix = np.array([[hf, coupling], [coupling, diagonal([*range(14), 15])]])
strings = np.array([[32767, 0], [16383+32768, 0]], dtype=np.uint64)
for count in (1, 2):
    roots, vectors = np.linalg.eigh(matrix[:count, :count])
    folder = Path('scratch')/f'ci{count}'
    folder.mkdir(exist_ok=True)
    np.savez(folder/'wavefunction.npz', U=np.eye(108), alpha=strings[:count], beta=strings[:count], coef=vectors[:, 0])
    verdict = json.loads(subprocess.check_output([sys.executable, 'check.py', folder]).splitlines()[-1])
    print(json.dumps(verdict), flush=True)
    assert verdict['valid'] and abs(verdict['energy']-roots[0]) < 1e-10
