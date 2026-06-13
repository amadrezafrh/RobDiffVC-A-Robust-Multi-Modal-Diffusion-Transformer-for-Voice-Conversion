"""Trainer module encapsulating streaming / batch MiniBatchKMeans logic.

The previous monolithic implementation is decomposed:
- data.py: file scanning & iteration
- sampling.py: frame counting & reservoir sampling
- logging_utils.py: aligned progress & validation logging
This trainer focuses only on orchestration & sklearn calls.
"""
from __future__ import annotations
import logging, random, math
from pathlib import Path
from typing import List, Optional, Tuple, Iterable

import numpy as np
import hydra
from omegaconf import DictConfig
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import pairwise_distances_argmin_min

from .data import list_feature_files, pick_subset, iter_frames, normalize_frames
from .sampling import estimate_total_frames, reservoir_sample_frames, build_warmup_matrix, fast_frame_sample
from .logging_utils import (
    format_progress_line, format_val_line, init_logs,
)

log = logging.getLogger(__name__)

# ---------------- shared helpers (deduplicated) ----------------
def batches_from_files(
    files: List[Path],
    batch_frames: int,
    l2_normalize: bool,
) -> Iterable[np.ndarray]:
    """Accumulate across files until batch_frames is reached, then yield a batch.
    Flush the tail as a smaller final batch.
    """
    buf, n = [], 0
    for f in files:
        arr = np.load(f, mmap_mode=None)  # (T, C) use memmap for sequential, copy slices into batches
        T = arr.shape[0]
        i = 0
        while i < T:
            take = min(batch_frames - n, T - i)
            piece = np.array(arr[i:i + take], copy=True)
            if l2_normalize:
                piece = normalize_frames(piece, True)   # uses your helper
            buf.append(piece)
            n += take
            i += take
            if n == batch_frames:
                yield np.concatenate(buf, axis=0)
                buf, n = [], 0
    if n:
        yield np.concatenate(buf, axis=0)

def build_estimator(kcfg: DictConfig, *, batch_size: int, streaming: bool) -> MiniBatchKMeans:
    """Factory for MiniBatchKMeans.

    Args:
        kcfg: kmeans config node.
        batch_size: batch size (frames) for partial_fit or fit.
        streaming: If True, configure single-iter partial_fit style (n_init=1, max_iter=1, compute_labels False).
    """
    common = dict(
        n_clusters=int(kcfg.n_clusters),
        init='k-means++',
        reassignment_ratio=float(kcfg.reassignment_ratio),
        random_state=int(kcfg.random_state),
        tol=float(kcfg.tol),
        max_no_improvement=int(kcfg.max_no_improvement),
        verbose=0,
    )
    if streaming:
        return MiniBatchKMeans(batch_size=batch_size, max_iter=1, n_init=1, compute_labels=False, **common)
    else:
        return MiniBatchKMeans(
            batch_size=int(kcfg.batch_size),
            max_iter=int(kcfg.max_iter),
            n_init=int(kcfg.n_init),
            compute_labels=bool(getattr(kcfg, 'compute_labels', False)),
            **common,
        )

def compute_batch_stats(km: MiniBatchKMeans, batch: np.ndarray, prev_centers: np.ndarray) -> tuple[float, float]:
    """Compute per-batch inertia sum (not normalised) and center drift, updating prev_centers in-place."""
    _, d = pairwise_distances_argmin_min(batch, km.cluster_centers_, metric='euclidean')
    bi = float((d * d).sum())
    diff = km.cluster_centers_ - prev_centers
    D = diff.shape[1]
    drift = float(np.linalg.norm(diff) / max(1e-12, (km.n_clusters * D) ** 0.5))
    prev_centers[:] = km.cluster_centers_
    return bi, drift

class KMeansTrainer:
    """MiniBatchKMeans trainer supporting batch .fit or streaming partial_fit.

    Args:
        cfg: Hydra configuration containing kmeans & dataset groups.
    """
    def __init__(self, cfg: DictConfig):
        from hydra.utils import get_original_cwd
        self.cfg = cfg
        self.kcfg = cfg.kmeans
        base = Path(get_original_cwd())
        processed = Path(cfg.dataset.input_dir)
        if not processed.is_absolute():
            processed = (base / processed).resolve()
        if not processed.exists():
            raise FileNotFoundError(f"processed_dir not found: {processed}")
        self.processed = processed
        self.features_root = self._choose_features_root(processed, cfg)
        self.save_dir = Path(self.kcfg.save_dir)
        if not self.save_dir.is_absolute():
            self.save_dir = (base / self.save_dir).resolve()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        random.seed(int(self.kcfg.random_state))
        np.random.seed(int(self.kcfg.random_state) % (2**32 - 1))
        all_files = list_feature_files(self.features_root, self.kcfg.features_glob)
        if not all_files:
            raise FileNotFoundError(f"No feature files under {self.features_root} (pattern {self.kcfg.features_glob})")
        self.sub_files = pick_subset(all_files, self.kcfg.percent_utts, self.kcfg.random_state)
        log.info(f"features_root={self.features_root} total={len(all_files)} subset={len(self.sub_files)}")
        stem = f"{self.kcfg.name}_k{self.kcfg.n_clusters}"
        self.progress_log_path = self.save_dir / f"{stem}.progress.log"
        self.val_log_path = self.save_dir / f"{stem}.val.log"
        init_logs(self.progress_log_path, self.val_log_path)

    # ---------------- internal helpers ----------------
    def _derive_features_root(self, processed_dir: Path, kmeans_name: str) -> Path:
        # Default: features live inside processed_dir/<name>. If input_dir points to .../wavs, back off to its parent.
        base_dir = processed_dir.parent if processed_dir.name.endswith("wavs") else processed_dir
        return base_dir / kmeans_name

    def _choose_features_root(self, processed_dir: Path, cfg: DictConfig) -> Path:
        # Resolve within processed_dir by default (or its parent if input_dir ends with "wavs").
        base_dir = processed_dir.parent if processed_dir.name.endswith("wavs") else processed_dir
        explicit = getattr(cfg.kmeans, 'features_root', None)
        if explicit:
            p = Path(explicit)
            return p if p.is_absolute() else (base_dir / p)
        if hasattr(cfg, 'semantic') and hasattr(cfg.semantic, 'name'):
            cand = base_dir / cfg.semantic.name
            if cand.exists():
                return cand
        return self._derive_features_root(processed_dir, cfg.kmeans.name)

    def _warmup_matrix(self, warmup_fpc: int) -> np.ndarray:
        mat = build_warmup_matrix(self.sub_files, int(self.kcfg.n_clusters), warmup_fpc, bool(self.kcfg.l2_normalize))
        log.info(f"warmup_frames={mat.shape[0]} target≈{max(int(self.kcfg.n_clusters)*warmup_fpc, int(self.kcfg.n_clusters))}")
        return mat

    def _build_batch_matrix(self) -> np.ndarray:
        frames_iter = iter_frames(self.sub_files, self.kcfg.l2_normalize)
        max_train_frames = int(getattr(self.kcfg, 'max_train_frames', 2_000_000))
        return reservoir_sample_frames(frames_iter, max_train_frames, self.kcfg.random_state)

    # ---------------- training modes ----------------
    def _train_batch(self) -> Tuple[MiniBatchKMeans, np.ndarray, str]:
        mat = self._build_batch_matrix()
        if mat.shape[0] < self.kcfg.n_clusters:
            raise ValueError("Not enough frames for n_clusters")
        km = build_estimator(self.kcfg, batch_size=int(self.kcfg.batch_size), streaming=False)
        km.fit(mat)
        return km, km.cluster_centers_.astype(np.float32), "batch_fit"

    def _train_streaming(self) -> Tuple[MiniBatchKMeans, np.ndarray, str]:
        kcfg = self.kcfg
        batch_frames = int(getattr(kcfg, 'batch_size_frames', kcfg.batch_size))
        epochs = int(getattr(kcfg, 'epochs', 2))
        shuffle_each = bool(getattr(kcfg, 'shuffle_each_epoch', True))
        warmup_fpc = int(getattr(kcfg, 'warmup_frames_per_cluster', 50))
        min_rel_improve = float(getattr(kcfg, 'min_rel_improve', 0.001))

        # logging cadence
        log_every_batches = int(getattr(kcfg, 'log_every_batches', 10))  # cadence by updates
        metrics_subsample = int(getattr(kcfg, 'metrics_subsample_frames', 0))  # 0 => use full batch

        # validation cadence
        val_frames_target = int(getattr(kcfg, 'val_frames', getattr(kcfg, 'val_frame', 0)))
        val_every_batches = int(getattr(kcfg, 'val_every_batches', 0))
        val_patience = int(getattr(kcfg, 'val_patience', 0))  # 0 disables mid-epoch early stop

        # progress: exact or approximate frame scan
        approx_scan = bool(getattr(kcfg, 'approx_scan', False))
        scan_max_files = int(getattr(kcfg, 'scan_max_files', 500))
        scan_seed = int(getattr(kcfg, 'scan_seed', 0))
        total_frames, feat_dim, exact_flag = estimate_total_frames(self.sub_files, approx_scan, scan_max_files, scan_seed)
        expected_batches = max(1, math.ceil(total_frames / batch_frames))
        log.info(f"frames_total={'~' if not exact_flag else ''}{total_frames} feat_dim={feat_dim} expected_batches={expected_batches}")

        # warm start
        warm_mat = self._warmup_matrix(warmup_fpc)
        km = build_estimator(kcfg, batch_size=batch_frames, streaming=True)  # n_init=1, max_iter=1, compute_labels=False
        km.partial_fit(warm_mat)
        prev_centers = km.cluster_centers_.copy()
        log.info(f"warmup done: centers={km.cluster_centers_.shape}")

        # fixed validation reservoir (optional)
        val_sample = None
        if val_frames_target > 0:
            try:
                val_sample = fast_frame_sample(self.sub_files, val_frames_target, bool(kcfg.l2_normalize), kcfg.random_state + 12345)
                if val_sample.shape[0] < val_frames_target:
                    # fallback to exact reservoir to top up
                    frames_iter = iter_frames(self.sub_files, bool(kcfg.l2_normalize))
                    val_sample = reservoir_sample_frames(frames_iter, val_frames_target, kcfg.random_state + 12345)
                log.info(f"validation_sample_shape={val_sample.shape}")
            except Exception as e:
                log.warning(f"validation sampling failed (fast then reservoir): {e}")
                val_sample = None

        def eval_val(km_obj: MiniBatchKMeans, sample: Optional[np.ndarray]) -> Optional[float]:
            if sample is None:
                return None
            _, vd = pairwise_distances_argmin_min(sample, km_obj.cluster_centers_, metric='euclidean')
            return float((vd * vd).mean())

        prev_epoch_if: Optional[float] = None
        prev_val_if: Optional[float] = None
        best_val_if = float('inf')
        no_imp = 0
        batches_seen = 0

        for ep in range(epochs):
            file_order = self.sub_files[:]
            if shuffle_each:
                random.shuffle(file_order)

            # epoch metrics (sampled on cadence)
            epoch_inertia_est = 0.0
            epoch_frames_est = 0

            with tqdm(total=expected_batches, desc=f"epoch {ep+1}/{epochs}", unit="batch", dynamic_ncols=True) as bar:
                # cross-file batches of ~batch_frames each
                for batch in batches_from_files(file_order, batch_frames, bool(kcfg.l2_normalize)):
                    km.partial_fit(batch)
                    batches_seen += 1
                    bar.update(1)  # progress first; keeps UI snappy

                    # ---------- training metrics on cadence ----------
                    do_log = (batches_seen % log_every_batches) == 0 or bar.n >= expected_batches
                    if do_log:
                        if metrics_subsample and batch.shape[0] > metrics_subsample:
                            idx = np.random.randint(0, batch.shape[0], size=metrics_subsample)
                            probe = batch[idx]
                            _, d = pairwise_distances_argmin_min(probe, km.cluster_centers_, metric='euclidean')
                            bi_est = float((d * d).sum()) * (batch.shape[0] / metrics_subsample)  # unbiased scale-up
                        else:
                            _, d = pairwise_distances_argmin_min(batch, km.cluster_centers_, metric='euclidean')
                            bi_est = float((d * d).sum())

                        epoch_inertia_est += bi_est
                        epoch_frames_est += batch.shape[0]
                        current_epoch_if = epoch_inertia_est / max(1, epoch_frames_est)

                        # drift since last log (RMS per center-dim)
                        diff = km.cluster_centers_ - prev_centers
                        D = diff.shape[1]
                        drift = float(np.linalg.norm(diff) / max(1e-12, (km.n_clusters * D) ** 0.5))
                        prev_centers[:] = km.cluster_centers_

                        bar.set_postfix_str(f"batch_if≈{bi_est / max(1, batch.shape[0]):.6f} drift={drift:.6f}")
                        try:
                            with self.progress_log_path.open('a', encoding='utf-8') as fp:
                                fp.write(format_progress_line({
                                    "epoch_batch": batches_seen,
                                    "batch_if": f"{bi_est / max(1, batch.shape[0]):.6f}",
                                    "drift": f"{drift:.6f}",
                                    "epoch_if_so_far": f"{current_epoch_if:.6f}",
                                }))
                        except Exception as e:
                            log.warning(f"Could not write progress log: {e}")

                    # ---------- validation on cadence ----------
                    if val_sample is not None and val_every_batches > 0 and (batches_seen % val_every_batches) == 0:
                        val_if = eval_val(km, val_sample)
                        try:
                            with self.val_log_path.open('a', encoding='utf-8') as fpv:
                                fpv.write(format_val_line({
                                    "epoch_batch": batches_seen,
                                    "val_if": f"{val_if:.6f}",
                                    "epoch_if": f"{(epoch_inertia_est / max(1, epoch_frames_est)):.6f}" if epoch_frames_est else "NA",
                                    "rel_gain": "-",
                                    "rel_gain_val": "-",
                                }))
                        except Exception as e:
                            log.warning(f"Could not write val log: {e}")

                        if val_if < best_val_if:
                            best_val_if = val_if
                            no_imp = 0
                        else:
                            no_imp += 1
                            if val_patience > 0 and no_imp >= val_patience:
                                log.info(f"Early stop mid-epoch: no validation improvement for {val_patience} checks")
                                val_patience=0
                                # break  # exit batch loop early

            # end epoch
            epoch_if = (epoch_inertia_est / max(1, epoch_frames_est)) if epoch_frames_est else float('inf')
            val_if = eval_val(km, val_sample)

            # epoch summaries
            try:
                with self.progress_log_path.open('a', encoding='utf-8') as fp:
                    fp.write(format_progress_line({
                        "epoch_batch": "SUMMARY",
                        "batch_if": "-",
                        "drift": "-",
                        "epoch_if_so_far": f"{epoch_if:.6f}",
                    }))
                rel_gain = ((prev_epoch_if - epoch_if) / max(1e-12, prev_epoch_if) * 100) if prev_epoch_if is not None else None
                rel_gain_val = ((prev_val_if - val_if) / max(1e-12, prev_val_if) * 100) if (prev_val_if is not None and val_if is not None) else None
                with self.val_log_path.open('a', encoding='utf-8') as fpv:
                    fpv.write(format_val_line({
                        "epoch_batch": "SUMMARY",
                        "val_if": f"{val_if:.6f}" if val_if is not None else "NA",
                        "epoch_if": f"{epoch_if:.6f}",
                        "rel_gain": f"{rel_gain:.3f}%" if rel_gain is not None else "NA",
                        "rel_gain_val": f"{rel_gain_val:.3f}%" if rel_gain_val is not None else "NA",
                    }))
            except Exception as e:
                log.warning(f"Could not write epoch summary: {e}")

            # console summary + early stop
            if prev_epoch_if is None:
                val_str = f"{val_if:.6f}" if val_if is not None else "NA"
                log.info(f"epoch {ep+1}: inertia_per_frame≈{epoch_if:.6f} val_if={val_str}")
            else:
                rel_gain = (prev_epoch_if - epoch_if) / max(1e-12, prev_epoch_if)
                msg = f"epoch {ep+1}: inertia_per_frame≈{epoch_if:.6f} Δrel={100*rel_gain:.3f}%"
                if val_if is not None and prev_val_if is not None:
                    val_rel_gain = (prev_val_if - val_if) / max(1e-12, prev_val_if)
                    msg += f" val_if={val_if:.6f} Δrel_val={100*val_rel_gain:.3f}%"
                elif val_if is not None:
                    msg += f" val_if={val_if:.6f}"
                log.info(msg)
                if val_rel_gain < min_rel_improve:
                    log.info("Early stop: relative gain below threshold")
                    break

            prev_epoch_if = epoch_if
            if val_if is not None:
                prev_val_if = val_if
                self.last_val_if = val_if

        self.last_train_if = prev_epoch_if
        return km, km.cluster_centers_.astype(np.float32), "partial_fit"


    # ---------------- public API ----------------
    def run(self) -> None:
        if bool(getattr(self.kcfg, 'dry_run', False)):
            log.info("dry_run=true → exit")
            return
        use_stream = bool(getattr(self.kcfg, 'use_partial_fit', True))
        model, centers, mode = self._train_streaming() if use_stream else self._train_batch()
        self._save(model, centers, mode)

    def _save(self, model: MiniBatchKMeans, centers: np.ndarray, mode: str) -> None:
        stem = f"{self.kcfg.name}_k{self.kcfg.n_clusters}"
        centroids_npy = self.save_dir / f"{stem}.npy"
        np.save(centroids_npy, centers)
        log.info(f"saved_centroids={centroids_npy}")

def run_kmeans(cfg: DictConfig) -> None:
    KMeansTrainer(cfg).run()

@hydra.main(config_path="../../configs")
def main(cfg: DictConfig):
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    run_kmeans(cfg)

if __name__ == "__main__":  # pragma: no cover
    main()
