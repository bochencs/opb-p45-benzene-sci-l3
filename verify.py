#!/usr/bin/env python3
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
STATE = 'submission/wavefunction.npz'
OUTPUT = 'results/official_check_output.txt'
VERDICT = 'results/verdict.json'
REQUIRED = {STATE, OUTPUT, VERDICT, 'README.md', 'trace/README.md', 'verify.py'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest():
    seen = set()
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        require(match, 'malformed checksum line')
        expected, name = match.groups()
        path = ROOT / name
        require(name not in seen and not Path(name).is_absolute()
                and '..' not in Path(name).parts and Path(name).as_posix() == name
                and path.resolve() == path and path.is_file(), 'invalid entry: ' + name)
        seen.add(name)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        require(digest.hexdigest() == expected, 'checksum mismatch: ' + name)
    missing = REQUIRED - seen
    require(not missing, 'missing checksums: ' + ', '.join(sorted(missing)))


def check_result():
    verdict = json.loads((ROOT / VERDICT).read_text(encoding='utf-8'))
    lines = (ROOT / OUTPUT).read_text(encoding='utf-8').splitlines()
    require(lines and json.loads(lines[-1]) == verdict, 'checker output differs from verdict')
    expected = dict(level='A', milestone='L3', score=56.8741, records_version='82bc51408edb',
                    energy=-231.4785452020555, ec_mEh=-756.7260710555104,
                    pairs=301832832, work=547272853, ndet=1000000)
    require(verdict['valid'] is True and all(verdict[key] == value for key, value in expected.items()),
            'unexpected replay result')
    count = verdict['ndet']
    require(type(count) is int and 1 <= count <= 1_000_000, 'invalid determinant count')
    return count


def check_state(count):
    layouts = {'U.npy': ('<f8', (108, 108)), 'coef.npy': ('<f8', (count,)),
               'alpha.npy': ('<u8', (count, 2)), 'beta.npy': ('<u8', (count, 2))}
    path = ROOT / STATE
    require(path.stat().st_size <= 80 * 2**20, 'oversized archive')
    with zipfile.ZipFile(path) as archive:
        require(sorted(archive.namelist()) == sorted(layouts), 'unexpected archive members')
        for name, (dtype, shape) in layouts.items():
            size = archive.getinfo(name).file_size
            require(size <= 20 * 2**20, 'oversized member: ' + name)
            with archive.open(name) as stream:
                require(stream.read(8) == b'\x93NUMPY\x01\x00', 'not NPY v1: ' + name)
                length, = struct.unpack('<H', stream.read(2))
                require(0 < length <= 10000, 'invalid header length: ' + name)
                header = stream.read(length)
                require(header.endswith(b'\n') and len(header) == length, 'bad header: ' + name)
                metadata = ast.literal_eval(header.decode('ascii'))
                require(metadata == dict(descr=dtype, fortran_order=False, shape=shape)
                        and metadata['fortran_order'] is False
                        and all(type(dim) is int for dim in metadata['shape']), 'bad layout: ' + name)
                require(size == 10 + length + 8 * math.prod(shape), 'bad payload size: ' + name)
        require(archive.testzip() is None, 'ZIP CRC failed')


if __name__ == '__main__':
    try:
        check_manifest()
        check_state(check_result())
    except Exception as error:
        sys.exit('FAIL: ' + str(error))
    print('PASS: SHA-256 manifest, NPZ layout and CRC, official verdict (A / L3, 56.8741)')
