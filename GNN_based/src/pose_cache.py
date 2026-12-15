#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""포즈 그래프 캐시의 저장·읽기. Step 2 가 쓰고 Step 3·4 가 읽습니다.

백엔드 셋을 지원하며 기본은 `blobpack` 입니다.

  blobpack  의존성 없음. 큰 파일 하나(`graphs.bin`)에 이어 붙이고, 인덱스
            (`graphs_index.pkl`)에 pose_id -> (offset, length) 를 둡니다. 읽을 때는
            seek 한 번입니다. **GPFS 에서 이 방식이 가장 안전합니다** — 공유 파일
            시스템은 작은 파일 40만 개의 메타데이터 조회를 몹시 싫어합니다.
  lmdb      `python-lmdb` 모듈이 있을 때만. (conda 의 `lmdb` 패키지는 C 라이브러리라
            파이썬에서 import 되지 않습니다. 파이썬 바인딩은 `python-lmdb` 입니다.)
  pt        포즈마다 파일 하나. 디버깅할 때만 쓰세요 — 46만 개 파일이 생깁니다.

레코드는 `zlib(pickle(dict))` 입니다. 측정값: 7.8 KB/pose, 디코드 0.06 ms.
"""
import sys

sys.dont_write_bytecode = True

import hashlib
import pickle
import zlib
from pathlib import Path

VERSION = 'pose_cache_1.0.0'
COMPRESS_LEVEL = 4
BACKENDS = ('blobpack', 'lmdb', 'pt')

BLOB_NAME = 'graphs.bin'
BLOB_INDEX = 'graphs_index.pkl'
LMDB_NAME = 'graphs.lmdb'
PT_DIR = 'graphs_pt'


def encode_graph(record):
    """그래프 한 개를 바이트로 직렬화합니다."""
    return zlib.compress(pickle.dumps(record, protocol=5), COMPRESS_LEVEL)


def decode_graph(blob):
    """캐시에서 읽은 바이트를 그래프로 되돌립니다."""
    return pickle.loads(zlib.decompress(blob))


def _pt_path(root, pose_id):
    digest = hashlib.sha1(pose_id.encode('utf-8')).hexdigest()
    return root / digest[:2] / f'{digest}.bin'


# ────────────────────────────────────────────────────────────────────────────
# 쓰기
# ────────────────────────────────────────────────────────────────────────────

class CacheWriter:
    """포즈 그래프를 pose_id 키로 저장합니다.

    writer 인자는 호출하는 쪽의 경로 보호 함수입니다. WORK_DIR 밖으로 새지 않도록
    디렉터리·파일 경로를 전부 이 함수로 확인합니다.
    """

    def __init__(self, out_dir, backend='blobpack', guard=None, append=False,
                 map_size_gb=64):
        if backend not in BACKENDS:
            raise ValueError(f'모르는 캐시 형식입니다: {backend} (가능: {BACKENDS})')
        self.backend = backend
        self.count = 0
        self.guard = guard or (lambda p: Path(p))
        out_dir = Path(out_dir)

        if backend == 'blobpack':
            self.path = self.guard(out_dir / BLOB_NAME)
            self.index_path = self.guard(out_dir / BLOB_INDEX)
            self.index = {}
            if append and self.index_path.is_file() and self.path.is_file():
                # --resume: 기존 인덱스를 이어받고 파일 끝에 덧붙입니다.
                self.index = pickle.loads(self.index_path.read_bytes())
            elif not append:
                for stale in (self.path, self.index_path):
                    if stale.exists():
                        stale.unlink()
            self.handle = self.path.open('ab')
            self.offset = self.handle.tell()
        elif backend == 'lmdb':
            try:
                import lmdb
            except ImportError:
                raise RuntimeError(
                    'python-lmdb 모듈이 없습니다. conda 의 `lmdb` 패키지는 C 라이브러리라 '
                    'import 되지 않습니다 — 파이썬 바인딩은 `python-lmdb` 입니다.\n'
                    '설치 없이 쓰려면 설정의 preprocess.cache_format 을 blobpack 으로 두세요.'
                ) from None
            self.path = self.guard(out_dir / LMDB_NAME)
            self.env = lmdb.open(str(self.path), map_size=int(map_size_gb * 1024 ** 3),
                                 subdir=True, lock=True)
            self.txn = self.env.begin(write=True)
            self.pending = 0
        else:
            self.path = self.guard(out_dir / PT_DIR)
            self.path.mkdir(parents=True, exist_ok=True)

    def put(self, pose_id, blob):
        if self.backend == 'blobpack':
            self.handle.write(blob)
            self.index[pose_id] = (self.offset, len(blob))
            self.offset += len(blob)
        elif self.backend == 'lmdb':
            self.txn.put(pose_id.encode('utf-8'), blob)
            self.pending += 1
            if self.pending >= 5000:
                self.txn.commit()
                self.txn = self.env.begin(write=True)
                self.pending = 0
        else:
            target = self.guard(_pt_path(self.path, pose_id))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        self.count += 1

    def flush_index(self):
        """인덱스를 중간 저장합니다. 중간에 죽어도 여기까지는 `--resume` 으로 이어집니다.

        이게 없으면 인덱스가 close() 에서 한 번만 쓰이므로, 작업이 끊겼을 때
        graphs.bin 은 남아도 **읽을 수 없는 상태**가 됩니다.
        """
        if self.backend != 'blobpack':
            return
        self.handle.flush()
        self.index_path.write_bytes(pickle.dumps(self.index, protocol=5))

    def close(self):
        if self.backend == 'blobpack':
            self.handle.flush()
            self.handle.close()
            # 인덱스는 마지막에 통째로 씁니다. 중간에 죽으면 인덱스가 갱신되지 않아
            # 그 실행분이 버려질 뿐, 기존 캐시는 멀쩡합니다.
            self.index_path.write_bytes(pickle.dumps(self.index, protocol=5))
        elif self.backend == 'lmdb':
            self.txn.commit()
            self.env.sync()
            self.env.close()

    @property
    def total_records(self):
        """캐시 전체의 레코드 수(이어쓰기 포함). 알 수 없으면 None.

        pt 백엔드는 파일을 전부 세어야 알 수 있어(46만 개) 돌려주지 않습니다.
        이번 실행에서 쓴 개수는 `count` 를 보세요.
        """
        if self.backend == 'blobpack':
            return len(self.index)
        if self.backend == 'lmdb':
            try:
                return int(self.env.stat()['entries'])
            except Exception:
                return None
        return None


# ────────────────────────────────────────────────────────────────────────────
# 읽기
# ────────────────────────────────────────────────────────────────────────────

class CacheReader:
    """캐시를 pose_id 로 읽습니다. 형식은 폴더를 보고 알아서 고릅니다.

    워커 프로세스마다 따로 열어야 합니다(파일 핸들을 fork 해서 나눠 쓰면 안 됩니다).
    PyTorch DataLoader 를 쓸 때는 `worker_init_fn` 에서 열거나, 첫 접근 때 지연해서
    여세요.
    """

    def __init__(self, out_dir, backend=None):
        out_dir = Path(out_dir)
        self.dir = out_dir
        if backend is None:
            if (out_dir / BLOB_INDEX).is_file():
                backend = 'blobpack'
            elif (out_dir / LMDB_NAME).exists():
                backend = 'lmdb'
            elif (out_dir / PT_DIR).is_dir():
                backend = 'pt'
            else:
                raise FileNotFoundError(f'{out_dir} 에서 캐시를 찾지 못했습니다.')
        self.backend = backend
        if backend == 'blobpack':
            self.index = pickle.loads((out_dir / BLOB_INDEX).read_bytes())
            self.handle = (out_dir / BLOB_NAME).open('rb')
        elif backend == 'lmdb':
            import lmdb
            self.env = lmdb.open(str(out_dir / LMDB_NAME), readonly=True, lock=False,
                                 subdir=True, readahead=False)
            self.txn = self.env.begin(write=False)
        else:
            self.root = out_dir / PT_DIR

    def __contains__(self, pose_id):
        if self.backend == 'blobpack':
            return pose_id in self.index
        if self.backend == 'lmdb':
            return self.txn.get(pose_id.encode('utf-8')) is not None
        return _pt_path(self.root, pose_id).is_file()

    def keys(self):
        """캐시에 있는 pose_id 전부(blobpack·lmdb 만)."""
        if self.backend == 'blobpack':
            return list(self.index)
        if self.backend == 'lmdb':
            with self.env.begin() as txn:
                return [k.decode('utf-8') for k, _ in txn.cursor()]
        raise NotImplementedError('pt 백엔드는 키 목록을 제공하지 않습니다.')

    def get(self, pose_id):
        """그래프 레코드 하나를 돌려줍니다. 없으면 KeyError."""
        if self.backend == 'blobpack':
            found = self.index.get(pose_id)
            if found is None:
                raise KeyError(pose_id)
            offset, length = found
            self.handle.seek(offset)
            blob = self.handle.read(length)
        elif self.backend == 'lmdb':
            blob = self.txn.get(pose_id.encode('utf-8'))
            if blob is None:
                raise KeyError(pose_id)
        else:
            path = _pt_path(self.root, pose_id)
            if not path.is_file():
                raise KeyError(pose_id)
            blob = path.read_bytes()
        return decode_graph(blob)

    def close(self):
        if self.backend == 'blobpack':
            self.handle.close()
        elif self.backend == 'lmdb':
            self.env.close()

    def __len__(self):
        if self.backend == 'blobpack':
            return len(self.index)
        if self.backend == 'lmdb':
            return int(self.env.stat()['entries'])
        return sum(1 for _ in self.root.rglob('*.bin'))
