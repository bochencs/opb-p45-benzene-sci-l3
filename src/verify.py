import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def publish(path, result):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(result, indent=2)+'\n')
    tmp.replace(path)


out = Path('out')
current = out/'NEW_BEST.json'
best = json.loads(current.read_text())['ec_mEh'] if current.exists() else float('inf')
while True:
    jobs = sorted(Path('queue').iterdir())
    if not jobs:
        if Path('DONE').exists():
            break
        time.sleep(1)
        continue
    job = min(jobs, key=lambda item: json.loads((item/'estimate.json').read_text())['estimate'])
    meta = json.loads((job/'estimate.json').read_text())
    raw = subprocess.check_output([sys.executable, 'check.py', job], timeout=3600)
    result = json.loads(raw.splitlines()[-1])
    print(job, meta, result, flush=True)
    if not result['valid'] or abs(meta['estimate']-result['ec_mEh']) > 1e-6:
        publish(job/'failed.json', result)
        job.rename(Path('scratch')/('failed-'+job.name))
        continue
    if result['ec_mEh'] >= best:
        shutil.rmtree(job)
        continue
    best = result['ec_mEh']
    dest = out/job.name
    wave = dest/'wavefunction.npz'
    publish(job/'verdict.json', result)
    job.rename(dest)
    result.update(meta, path=str(wave), sha256=hashlib.sha256(wave.read_bytes()).hexdigest())
    publish(current, result)
    if best < -756.73:
        publish(out/'RECORD.txt', result)
    if best <= -761.51:
        publish(out/'L4.txt', result)
