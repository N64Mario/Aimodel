"""Build the voice's .index (RVC 2.2 ``train_index`` logic): IVF-Flat over training features.

python tools/rvc_make_index.py EXP_DIR OUT.index
"""

from __future__ import annotations

import sys
from pathlib import Path

import faiss  # type: ignore[import-not-found]
import numpy as np


def main(exp: Path, out: Path) -> int:
    feats = sorted((exp / "3_feature768").glob("*.npy"))
    big = np.concatenate([np.load(p) for p in feats], 0).astype(np.float32)
    rng = np.random.default_rng(0)
    big = big[rng.permutation(len(big))]
    if len(big) > 200_000:
        from sklearn.cluster import MiniBatchKMeans  # type: ignore[import-not-found]

        big = (
            MiniBatchKMeans(n_clusters=10000, batch_size=2048, compute_labels=False, init="random")
            .fit(big)
            .cluster_centers_.astype(np.float32)
        )
    n_ivf = min(int(16 * np.sqrt(len(big))), len(big) // 39)
    index = faiss.index_factory(big.shape[1], f"IVF{n_ivf},Flat")
    faiss.extract_index_ivf(index).nprobe = 1
    index.train(big)
    for i in range(0, len(big), 8192):
        index.add(big[i : i + 8192])
    faiss.write_index(index, str(out))
    print(f"index: {len(big)} vectors, IVF{n_ivf} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
