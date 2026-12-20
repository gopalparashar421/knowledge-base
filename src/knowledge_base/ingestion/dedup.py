import numpy as np
from datasketch import MinHash, MinHashLSH

NUM_PERM = 128
SCHEME = "affine32"
_SHINGLE = 5


def minhash(text: str) -> MinHash:
    words = text.lower().split()
    mh = MinHash(num_perm=NUM_PERM, scheme=SCHEME)
    if len(words) < _SHINGLE:
        mh.update(" ".join(words).encode())
        return mh
    for i in range(len(words) - _SHINGLE + 1):
        mh.update(" ".join(words[i : i + _SHINGLE]).encode())
    return mh


def to_bytes(mh: MinHash) -> bytes:
    return np.asarray(mh.hashvalues, dtype=np.uint32).tobytes()


def from_bytes(data: bytes) -> MinHash:
    values = np.frombuffer(data, dtype=np.uint32).copy()
    return MinHash(num_perm=NUM_PERM, hashvalues=values, scheme=SCHEME)


class NearDuplicateIndex:
    """MinHash LSH over chunk bodies. Keys are chunk ids."""

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold
        # Banding tuned for the threshold itself misses ~25% of pairs just above it, so
        # candidates come from a looser LSH and are verified against the real threshold.
        self._lsh = MinHashLSH(threshold=max(0.5, threshold - 0.2), num_perm=NUM_PERM)
        self._hashes: dict[str, MinHash] = {}

    def add(self, key: str, mh: MinHash) -> None:
        if key not in self._hashes:
            self._lsh.insert(key, mh)
            self._hashes[key] = mh

    def find(self, mh: MinHash) -> str | None:
        """Best match above the threshold, verified with the estimated Jaccard similarity."""
        best, best_sim = None, self.threshold
        for key in self._lsh.query(mh):
            sim = mh.jaccard(self._hashes[key])
            if sim >= best_sim:
                best, best_sim = key, sim
        return best

    def __len__(self) -> int:
        return len(self._hashes)
