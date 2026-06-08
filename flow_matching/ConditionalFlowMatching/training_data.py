"""Flow-Matching training-sample construction for the conditional bag-world task.

Each training tuple is built by:
  1. jointly sampling (I, theta_1) from the simulator (pairs from p(I, theta)),
  2. sampling noise      theta_0 ~ N(0, I_2),
  3. sampling time       t       ~ Uniform(0, 1),
  4. forming the linear path  theta_t = (1 - t) * theta_0 + t * theta_1,
  5. setting the target       u_t     = theta_1 - theta_0.

Images and centers are normalized so the model sees roughly unit-scale inputs.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import torch
except ImportError:  # pragma: no cover - torch is expected in this project.
    torch = None

from .data_gen import IMG_SIZE, generate_batch

IMAGE_MAX: float = 255.0
CENTER_OFFSET: float = IMG_SIZE / 2.0
CENTER_SCALE: float = IMG_SIZE / 2.0


def _resolve_tqdm(progress: bool) -> Callable[..., Any] | None:
    """Return a notebook-friendly tqdm callable when progress bars are requested."""
    if not progress:
        return None
    try:
        from tqdm.notebook import tqdm as notebook_tqdm

        return notebook_tqdm
    except Exception:
        try:
            from tqdm.auto import tqdm as auto_tqdm

            return auto_tqdm
        except Exception:
            return None


def _resolve_torch_device(device: str | None = None) -> "torch.device":
    if torch is None:
        raise ImportError("PyTorch is required for sinkhorn matching.")
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sinkhorn_plan_batched(
    cost: "torch.Tensor",
    *,
    epsilon: float,
    n_iters: int,
) -> "torch.Tensor":
    """Batched Sinkhorn in log domain with uniform marginals."""
    if epsilon <= 0:
        raise ValueError("sinkhorn_epsilon must be positive")
    if n_iters <= 0:
        raise ValueError("sinkhorn_iters must be positive")

    nb, b, _ = cost.shape
    log_k = -cost / epsilon
    log_u = torch.full((nb, b), -np.log(b), device=cost.device, dtype=cost.dtype)
    log_v = torch.full((nb, b), -np.log(b), device=cost.device, dtype=cost.dtype)
    f = torch.zeros_like(log_u)
    g = torch.zeros_like(log_v)

    for _ in range(n_iters):
        f = log_u - torch.logsumexp(log_k + g[:, None, :], dim=2)
        g = log_v - torch.logsumexp(log_k + f[:, :, None], dim=1)

    log_p = log_k + f[:, :, None] + g[:, None, :]
    return torch.exp(log_p)


def _compute_sinkhorn_block_matching(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    *,
    seed: int,
    block_size: int,
    block_batch_size: int,
    sinkhorn_epsilon: float,
    sinkhorn_iters: int,
    sinkhorn_device: str | None,
    verbose: bool = False,
) -> np.ndarray:
    """Approximate one-to-one matching via blockwise batched Sinkhorn + local assignment."""
    if base_samples.ndim != 2 or data_samples.ndim != 2:
        raise ValueError("base_samples and data_samples must be rank-2 arrays")
    if base_samples.shape != data_samples.shape:
        raise ValueError("base_samples and data_samples must have matching shapes")
    if block_size <= 1:
        raise ValueError("sinkhorn_block_size must be >= 2")
    if block_batch_size <= 0:
        raise ValueError("sinkhorn_block_batch_size must be positive")

    torch_device = _resolve_torch_device(sinkhorn_device)
    x0 = np.asarray(base_samples, dtype=np.float32)
    x1 = np.asarray(data_samples, dtype=np.float32)
    n = x0.shape[0]
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n)

    perm = np.empty(n, dtype=np.int64)
    n_full = n // block_size
    tail_start = n_full * block_size
    n_tail = n - tail_start

    tqdm_fn = _resolve_tqdm(verbose)
    pbar = None
    if tqdm_fn is not None:
        total_units = n_full + (1 if n_tail > 0 else 0)
        pbar = tqdm_fn(
            total=max(total_units, 1),
            desc="Sinkhorn matching",
            unit="block",
        )
        pbar.set_postfix_str(f"device={torch_device}")
    elif verbose:
        print(
            f"[sinkhorn] n={n}, block_size={block_size}, full_blocks={n_full}, "
            f"tail={n_tail}, device={torch_device}",
            flush=True,
        )

    if n_full > 0:
        block_index_matrix = shuffled[:tail_start].reshape(n_full, block_size)
        for start in range(0, n_full, block_batch_size):
            end = min(start + block_batch_size, n_full)
            ids_batch = block_index_matrix[start:end]

            x0_batch = torch.from_numpy(x0[ids_batch]).to(torch_device)
            x1_batch = torch.from_numpy(x1[ids_batch]).to(torch_device)
            cost_batch = ((x0_batch[:, :, None, :] - x1_batch[:, None, :, :]) ** 2).sum(dim=3)
            plan_batch = _sinkhorn_plan_batched(
                cost_batch,
                epsilon=sinkhorn_epsilon,
                n_iters=sinkhorn_iters,
            )
            plan_np = plan_batch.detach().cpu().numpy()

            for k in range(ids_batch.shape[0]):
                ids = ids_batch[k]
                row_ind, col_ind = linear_sum_assignment(-plan_np[k])
                order = np.argsort(row_ind)
                perm[ids] = ids[col_ind[order]]

            if pbar is not None:
                pbar.update(end - start)
            elif verbose:
                print(
                    f"[sinkhorn] processed block batches {start + 1}-{end} / {n_full}",
                    flush=True,
                )

    if tail_start < n:
        tail_ids = shuffled[tail_start:]
        x0_tail = x0[tail_ids]
        x1_tail = x1[tail_ids]
        # Squared Euclidean cost matrix (m, m) for Hungarian matching on the tail.
        tail_cost = np.sum((x0_tail[:, None, :] - x1_tail[None, :, :]) ** 2, axis=2)
        if pbar is not None:
            pbar.set_postfix_str(f"tail Hungarian m={len(tail_ids)}")
        elif verbose:
            print(f"[sinkhorn] exact OT on tail subset (m={len(tail_ids)})", flush=True)
        row_ind, col_ind = linear_sum_assignment(tail_cost)
        order = np.argsort(row_ind)
        perm[tail_ids] = tail_ids[col_ind[order]]
        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.set_postfix_str("done")
        pbar.close()

    return perm


def normalize_image(img: np.ndarray) -> np.ndarray:
    """Map pixel intensities from [0, 255] to [0, 1]."""
    return np.asarray(img, dtype=np.float32) / IMAGE_MAX


def denormalize_image(img_norm: np.ndarray) -> np.ndarray:
    return np.asarray(img_norm, dtype=np.float32) * IMAGE_MAX


def normalize_center(c: np.ndarray) -> np.ndarray:
    """Shift+scale (c_x, c_y) so that the image frame [0, IMG_SIZE] maps to [-1, 1]."""
    return (np.asarray(c, dtype=np.float32) - CENTER_OFFSET) / CENTER_SCALE


def denormalize_center(c_norm: np.ndarray) -> np.ndarray:
    return np.asarray(c_norm, dtype=np.float32) * CENTER_SCALE + CENTER_OFFSET


def sample_joint_pairs(
    n: int,
    seed: int | None = None,
    *,
    apply_augmentations: bool = True,
) -> dict[str, np.ndarray | list[str]]:
    """Draw n joint (I, theta_1) pairs from the simulator, returning normalized tensors.

    Returns a dict with:
      - 'image':    (n, 1, H, W) float32 in [0, 1]
      - 'theta_1':  (n, 2)       float32 in roughly [-1, 1]
      - 'image_raw':(n, H, W)    float32 in [0, 255]  -- kept for visualization
      - 'theta_1_raw': (n, 2)    float32 in pixel coordinates
      - 'category': list[str]
    """
    images_raw, centers_raw, cats = generate_batch(
        n, seed=seed, apply_augmentations=apply_augmentations
    )
    images_norm = normalize_image(images_raw)[:, None, :, :]
    theta_1_norm = normalize_center(centers_raw)
    return {
        "image": images_norm.astype(np.float32),
        "theta_1": theta_1_norm.astype(np.float32),
        "image_raw": images_raw,
        "theta_1_raw": centers_raw,
        "category": cats,
    }


def make_fm_training_batch(
    n: int,
    seed: int | None = None,
    *,
    apply_augmentations: bool = True,
    matching_method: str = "random",
    sinkhorn_block_size: int = 256,
    sinkhorn_block_batch_size: int = 8,
    sinkhorn_epsilon: float = 0.25,
    sinkhorn_iters: int = 160,
    sinkhorn_device: str | None = None,
    sinkhorn_verbose: bool = False,
) -> dict[str, np.ndarray | list[str]]:
    """Build a full batch of Flow-Matching training samples with a linear path.

    Returns a dict with:
      - 'image':   (n, 1, H, W) float32 in [0, 1]         -- conditioning observation I
      - 'theta_0': (n, 2)       float32                    -- noise  ~ N(0, I_2)
      - 'theta_1': (n, 2)       float32                    -- normalized ground-truth center
      - 't':       (n,)         float32 in [0, 1]          -- interpolation time
      - 'theta_t': (n, 2)       float32                    -- (1 - t) * theta_0 + t * theta_1
      - 'u_t':     (n, 2)       float32                    -- target velocity theta_1 - theta_0
      - 'category':list[str]                               -- per-sample regime label

    Pairing options:
      - matching_method='random': independent Gaussian coupling (default).
      - matching_method='sinkhorn': rematch (theta_0, theta_1) with blockwise Sinkhorn.
    """
    joint = sample_joint_pairs(n, seed=seed, apply_augmentations=apply_augmentations)
    theta_1 = joint["theta_1"]

    # Offset the rng stream so noise/time don't collide with the simulator seed.
    noise_seed = None if seed is None else seed + 1_000_003
    rng = np.random.default_rng(noise_seed)
    theta_0 = rng.standard_normal(size=(n, 2)).astype(np.float32)
    t = rng.uniform(0.0, 1.0, size=(n,)).astype(np.float32)

    method = matching_method.strip().lower()
    if method == "sinkhorn":
        sinkhorn_seed = 0 if noise_seed is None else noise_seed + 29
        perm = _compute_sinkhorn_block_matching(
            theta_0,
            theta_1,
            seed=sinkhorn_seed,
            block_size=sinkhorn_block_size,
            block_batch_size=sinkhorn_block_batch_size,
            sinkhorn_epsilon=sinkhorn_epsilon,
            sinkhorn_iters=sinkhorn_iters,
            sinkhorn_device=sinkhorn_device,
            verbose=sinkhorn_verbose,
        )
        theta_1 = theta_1[perm]
        image = joint["image"][perm]
        category = [joint["category"][int(i)] for i in perm]
    elif method == "random":
        image = joint["image"]
        category = joint["category"]
    else:
        raise ValueError("matching_method must be one of: 'random', 'sinkhorn'")

    theta_t = (1.0 - t[:, None]) * theta_0 + t[:, None] * theta_1
    u_t = theta_1 - theta_0

    return {
        "image": image,
        "theta_0": theta_0,
        "theta_1": theta_1,
        "t": t,
        "theta_t": theta_t.astype(np.float32),
        "u_t": u_t.astype(np.float32),
        "category": category,
    }


def make_matched_fm_pairs(
    n: int,
    seed: int | None = None,
    *,
    apply_augmentations: bool = True,
    matching_method: str = "random",
    sinkhorn_block_size: int = 256,
    sinkhorn_block_batch_size: int = 8,
    sinkhorn_epsilon: float = 0.25,
    sinkhorn_iters: int = 160,
    sinkhorn_device: str | None = None,
    sinkhorn_verbose: bool = False,
) -> dict[str, np.ndarray]:
    """
    Build and return matched training pairs (theta_0, theta_1, image) without sampling time.

    This is useful for splitting data creation from model optimization.
    """
    batch = make_fm_training_batch(
        n=n,
        seed=seed,
        apply_augmentations=apply_augmentations,
        matching_method=matching_method,
        sinkhorn_block_size=sinkhorn_block_size,
        sinkhorn_block_batch_size=sinkhorn_block_batch_size,
        sinkhorn_epsilon=sinkhorn_epsilon,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_device=sinkhorn_device,
        sinkhorn_verbose=sinkhorn_verbose,
    )
    theta_0 = np.asarray(batch["theta_0"], dtype=np.float32)
    theta_1 = np.asarray(batch["theta_1"], dtype=np.float32)
    image = np.asarray(batch["image"], dtype=np.float32)
    category = np.asarray(batch["category"], dtype=str)
    diff = theta_1 - theta_0
    matching_sq_cost = float(np.sum(diff * diff))
    return {
        "theta_0": theta_0,
        "theta_1": theta_1,
        "image": image,
        "category": category,
        "matching_sq_cost": np.array([matching_sq_cost], dtype=np.float64),
        "matching_method": np.array([matching_method], dtype="<U32"),
    }


def build_fm_training_tuples_from_pairs(
    theta_0: np.ndarray,
    theta_1: np.ndarray,
    image: np.ndarray,
    *,
    n_time_samples: int = 100_000,
    seed: int = 0,
    chunk_size: int | None = None,
    show_progress: bool = False,
    progress_desc: str = "Building FM tuples",
) -> dict[str, np.ndarray]:
    """Sample indexed FM tuples from fixed matched pairs.

    If ``show_progress`` is enabled, tuple construction runs in chunks so a notebook
    tqdm bar can update incrementally while indexing large arrays.
    """
    x0 = np.asarray(theta_0, dtype=np.float32)
    x1 = np.asarray(theta_1, dtype=np.float32)
    img = np.asarray(image, dtype=np.float32)
    if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[1] != 2:
        raise ValueError("theta_0 and theta_1 must have shape (n, 2) and match")
    if img.ndim != 4 or img.shape[0] != x0.shape[0]:
        raise ValueError("image must have shape (n, 1, H, W) and match theta arrays")
    if n_time_samples <= 0:
        raise ValueError("n_time_samples must be positive")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive when provided")

    rng = np.random.default_rng(seed)
    n = x0.shape[0]
    idx = rng.integers(0, n, size=n_time_samples)
    t = rng.uniform(0.0, 1.0, size=(n_time_samples,)).astype(np.float32)

    if chunk_size is None:
        chunk_size = n_time_samples if not show_progress else min(100_000, n_time_samples)

    x0s = np.empty((n_time_samples, 2), dtype=np.float32)
    x1s = np.empty((n_time_samples, 2), dtype=np.float32)
    imgs = np.empty((n_time_samples, *img.shape[1:]), dtype=np.float32)
    theta_t = np.empty((n_time_samples, 2), dtype=np.float32)
    u_t = np.empty((n_time_samples, 2), dtype=np.float32)

    tqdm_fn = _resolve_tqdm(show_progress)
    starts = range(0, n_time_samples, chunk_size)
    if tqdm_fn is not None:
        starts = tqdm_fn(
            starts,
            total=math.ceil(n_time_samples / chunk_size),
            desc=progress_desc,
            unit="chunk",
        )

    for start in starts:
        end = min(start + chunk_size, n_time_samples)
        idx_chunk = idx[start:end]
        t_chunk = t[start:end]

        x0_chunk = x0[idx_chunk]
        x1_chunk = x1[idx_chunk]
        imgs_chunk = img[idx_chunk]

        x0s[start:end] = x0_chunk
        x1s[start:end] = x1_chunk
        imgs[start:end] = imgs_chunk
        theta_t[start:end] = (1.0 - t_chunk[:, None]) * x0_chunk + t_chunk[:, None] * x1_chunk
        u_t[start:end] = x1_chunk - x0_chunk

    return {
        "theta_0": x0s,
        "theta_1": x1s,
        "image": imgs,
        "t": t,
        "theta_t": theta_t,
        "u_t": u_t,
    }


def save_matched_fm_pairs(
    output_path: str | Path,
    *,
    theta_0: np.ndarray,
    theta_1: np.ndarray,
    image: np.ndarray,
    category: np.ndarray | list[str],
    matching_method: str,
    matching_sq_cost: float,
    show_progress: bool = False,
    progress_desc: str = "Saving matched pairs",
) -> Path:
    """Save matched (theta_0, theta_1, image) pairs for later FM training."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    tqdm_fn = _resolve_tqdm(show_progress)
    if tqdm_fn is not None:
        with tqdm_fn(desc=progress_desc, unit="tick") as pbar:
            pbar.set_postfix_str("casting arrays")
            theta_0_arr = np.asarray(theta_0, dtype=np.float32)
            theta_1_arr = np.asarray(theta_1, dtype=np.float32)
            image_arr = np.asarray(image, dtype=np.float32)
            category_arr = np.asarray(category, dtype=str)
            pbar.update(1)

            err: list[BaseException] = []

            def _save_job() -> None:
                try:
                    np.savez_compressed(
                        target,
                        theta_0=theta_0_arr,
                        theta_1=theta_1_arr,
                        image=image_arr,
                        category=category_arr,
                        matching_method=np.array([matching_method], dtype="<U32"),
                        matching_sq_cost=np.array([float(matching_sq_cost)], dtype=np.float64),
                    )
                except BaseException as exc:  # pragma: no cover - propagate after join.
                    err.append(exc)

            pbar.set_postfix_str("compressing and writing .npz")
            worker = threading.Thread(target=_save_job, daemon=True)
            worker.start()
            while worker.is_alive():
                time.sleep(0.25)
                pbar.update(1)
            worker.join()
            if err:
                raise err[0]

            # Heartbeat-style progress has unknown length; lock the final denominator
            # so notebook output shows n/n instead of n/? at completion.
            pbar.total = 191
            pbar.refresh()
            pbar.set_postfix_str("done")
            pbar.update(1)
    else:
        np.savez_compressed(
            target,
            theta_0=np.asarray(theta_0, dtype=np.float32),
            theta_1=np.asarray(theta_1, dtype=np.float32),
            image=np.asarray(image, dtype=np.float32),
            category=np.asarray(category, dtype=str),
            matching_method=np.array([matching_method], dtype="<U32"),
            matching_sq_cost=np.array([float(matching_sq_cost)], dtype=np.float64),
        )
    return target


def save_fm_training_bundle(
    output_path: str | Path,
    *,
    theta_0: np.ndarray,
    theta_1: np.ndarray,
    image: np.ndarray,
    t: np.ndarray,
    theta_t: np.ndarray,
    u_t: np.ndarray,
) -> Path:
    """Save explicit FM tuples (theta_t, t, image, u_t) for inspection/reproducibility."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        theta_0=np.asarray(theta_0, dtype=np.float32),
        theta_1=np.asarray(theta_1, dtype=np.float32),
        image=np.asarray(image, dtype=np.float32),
        t=np.asarray(t, dtype=np.float32),
        theta_t=np.asarray(theta_t, dtype=np.float32),
        u_t=np.asarray(u_t, dtype=np.float32),
    )
    return target
