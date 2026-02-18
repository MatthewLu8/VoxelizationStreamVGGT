"""
Voxel-based Dynamic Token Compression for StreamVGGT KV Cache.

Compresses the KV cache of the Global Attention layers by:
1. Computing per-patch 3D coordinates from the Point Head output.
2. Voxelizing old frames' patch tokens in 3D space.
3. Keeping only the most recent token per voxel (dropping redundant older tokens).
4. Reshaping back to the original 5D KV format as "virtual frames".
5. Preserving original 2D positions of kept tokens for correct RoPE application.

This keeps the total KV cache at a fixed size of (n + k) * P tokens,
where n = number of recent frames (uncompressed) and k = number of
virtual compressed frames.
"""

import torch


def compute_patch_3d_coords(pts3d, patch_size=14):
    """
    Compute a representative 3D coordinate for each patch token by
    averaging the dense point map within each patch_size x patch_size region.

    Args:
        pts3d: (B, H, W, 3) dense 3D point map from Point Head.
        patch_size: int, spatial size of each ViT patch.

    Returns:
        (B, num_patches, 3) average 3D coordinate per patch.
    """
    B, H, W, _ = pts3d.shape
    pH = H // patch_size
    pW = W // patch_size

    # Crop to exact multiple of patch_size
    pts = pts3d[:, :pH * patch_size, :pW * patch_size, :]

    # Reshape into (B, pH, pW, patch_size*patch_size, 3)
    pts = pts.reshape(B, pH, patch_size, pW, patch_size, 3)
    pts = pts.permute(0, 1, 3, 2, 4, 5).reshape(B, pH * pW, patch_size * patch_size, 3)

    # Handle NaN / Inf from occluded or invalid regions
    valid = torch.isfinite(pts).all(dim=-1, keepdim=True)  # (B, N, patch_area, 1)
    pts_clean = pts.clone()
    pts_clean[~valid.expand_as(pts)] = 0.0
    count = valid.float().sum(dim=2).clamp(min=1)  # (B, N, 1)
    avg = pts_clean.sum(dim=2) / count  # (B, N, 3)

    return avg


def adaptive_voxelize(coords_3d, target_count, max_iters=30, tol=0.05):
    """
    Binary-search for a voxel_size that produces approximately target_count
    non-empty voxels from the given 3D coordinates.

    Args:
        coords_3d: (N, 3) 3D coordinates on the SAME device (CPU or CUDA).
        target_count: int, desired number of voxels.
        max_iters: maximum binary-search iterations.
        tol: relative tolerance (e.g. 0.05 = 5%).

    Returns:
        voxel_indices: (N,) long tensor mapping each point to its voxel id.
        num_voxels: int, actual number of voxels found.
        voxel_centers: (num_voxels, 3) center coordinate of each voxel.
    """
    valid_mask = torch.isfinite(coords_3d).all(dim=-1)
    valid_coords = coords_3d[valid_mask]

    if valid_coords.shape[0] == 0 or target_count <= 0:
        indices = torch.zeros(coords_3d.shape[0], dtype=torch.long,
                              device=coords_3d.device)
        center = torch.zeros(1, 3, device=coords_3d.device, dtype=coords_3d.dtype)
        return indices, 1, center

    # Bounding box
    min_c = valid_coords.min(dim=0).values
    max_c = valid_coords.max(dim=0).values
    bbox_diag = (max_c - min_c).norm().item()

    if bbox_diag < 1e-8:
        indices = torch.zeros(coords_3d.shape[0], dtype=torch.long,
                              device=coords_3d.device)
        return indices, 1, valid_coords[:1].clone()

    # Binary search bounds for voxel_size
    lo = bbox_diag / (max(target_count, 1) ** (1.0 / 3.0)) * 0.01
    hi = bbox_diag * 2.0

    best_inv = None
    best_n = 0

    for _ in range(max_iters):
        mid = (lo + hi) / 2.0
        grid = torch.floor(valid_coords / mid).long()
        _, inv = torch.unique(grid, dim=0, return_inverse=True)
        n_v = inv.max().item() + 1

        best_inv = inv
        best_n = n_v

        if abs(n_v - target_count) / max(target_count, 1) < tol:
            break
        if hi - lo < 1e-10:
            break

        if n_v > target_count:
            lo = mid   # bigger voxels → fewer voxels
        else:
            hi = mid   # smaller voxels → more voxels

    # Compute voxel centers via scatter
    centers = torch.zeros(best_n, 3, device=valid_coords.device,
                          dtype=valid_coords.dtype)
    counts = torch.zeros(best_n, 1, device=valid_coords.device,
                         dtype=valid_coords.dtype)
    idx_exp = best_inv.unsqueeze(-1).expand(-1, 3)
    centers.scatter_add_(0, idx_exp, valid_coords)
    counts.scatter_add_(0, best_inv.unsqueeze(-1),
                        torch.ones(valid_coords.shape[0], 1,
                                   device=valid_coords.device,
                                   dtype=valid_coords.dtype))
    counts = counts.clamp(min=1)
    centers = centers / counts

    # Map back to full index set (invalid points go to voxel 0)
    full_indices = torch.zeros(coords_3d.shape[0], dtype=torch.long,
                               device=coords_3d.device)
    full_indices[valid_mask] = best_inv

    return full_indices, best_n, centers


def _voxel_keep_recent(features, voxel_indices, num_voxels):
    """
    For each voxel, keep only the most recent token (highest flat index).

    Tokens are assumed to be ordered by frame: frame 0's patches first,
    then frame 1's, etc. So the highest flat index within a voxel
    corresponds to the most recent frame.

    Args:
        features: (B, H, N, D) — B=batch, H=heads, N=tokens, D=head_dim.
        voxel_indices: (N,) long tensor — voxel id for each token.
        num_voxels: int.

    Returns:
        selected: (B, H, num_voxels, D).
        selected_indices: (num_voxels,) long tensor — flat index of the kept
            token for each voxel (indexes into the N dimension).
    """
    B, H, N, D = features.shape
    device = features.device

    token_idx = torch.arange(N, device=device, dtype=torch.long)

    # For each voxel, find the token with the maximum flat index (most recent).
    # Initialize to 0 so that even if scatter_reduce has issues, we have a valid index.
    selected_indices = torch.zeros(num_voxels, dtype=torch.long, device=device)
    selected_indices.scatter_reduce_(
        0, voxel_indices, token_idx, reduce='amax', include_self=False
    )

    # Gather the selected tokens: index into the N (dim=2) dimension
    idx_expanded = selected_indices.view(1, 1, num_voxels, 1).expand(B, H, num_voxels, D)
    selected = features.gather(2, idx_expanded)  # (B, H, num_voxels, D)

    return selected, selected_indices


def _pad_or_truncate(tensor, target_len, dim=2):
    """
    Pad (by repeating last element) or truncate tensor along `dim`
    so that tensor.shape[dim] == target_len.
    """
    current = tensor.shape[dim]
    if current == target_len:
        return tensor
    if current > target_len:
        # Truncate: keep the first target_len entries
        slices = [slice(None)] * tensor.dim()
        slices[dim] = slice(0, target_len)
        return tensor[tuple(slices)].contiguous()
    # Pad: repeat the last entry
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(current - 1, current)
    last = tensor[tuple(slices)]  # shape with 1 along dim
    pad_count = target_len - current
    repeats = [1] * tensor.dim()
    repeats[dim] = pad_count
    padding = last.repeat(*repeats)
    return torch.cat([tensor, padding], dim=dim).contiguous()


def _pad_or_truncate_2d(tensor, target_len, dim=1):
    """
    Pad (by repeating last element) or truncate a 2D/3D tensor along `dim`.
    """
    current = tensor.shape[dim]
    if current == target_len:
        return tensor
    if current > target_len:
        slices = [slice(None)] * tensor.dim()
        slices[dim] = slice(0, target_len)
        return tensor[tuple(slices)].contiguous()
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(current - 1, current)
    last = tensor[tuple(slices)]
    pad_count = target_len - current
    repeats = [1] * tensor.dim()
    repeats[dim] = pad_count
    padding = last.repeat(*repeats)
    return torch.cat([tensor, padding], dim=dim).contiguous()


def compress_kv_cache(
    past_key_values,
    all_patch_coords,
    patch_start_idx,
    num_patches,
    target_k,
    keep_n,
    past_positions=None,
):
    """
    Compress the KV cache by voxelizing old frames' patch tokens in 3D.
    For each voxel, only the most recent token is kept; older redundant
    tokens are dropped. Original 2D positions of kept tokens are preserved
    for correct RoPE application.

    The KV cache is split into:
      - Old frames (indices 0 .. S-keep_n-1): compressed via voxelization
        into target_k "virtual frames".
      - Recent frames (indices S-keep_n .. S-1): kept unchanged.

    After compression the cache has exactly (target_k + keep_n) frames.

    Args:
        past_key_values: list of (k, v) tuples, length = num_layers.
            Each k/v shape: (B, num_heads, S, P, head_dim).
        all_patch_coords: list of tensors, one per frame currently in cache.
            Each tensor: (B, num_patches, 3).
        patch_start_idx: int — where patch tokens start (typically 5).
        num_patches: int — number of patch tokens per frame (typically 1036).
        target_k: int — number of virtual compressed frames.
        keep_n: int — number of recent frames to keep uncompressed.
        past_positions: (B, S_cached * P, 2) — 2D grid positions for all
            cached tokens. P = patch_start_idx + num_patches. None if
            position tracking is disabled.

    Returns:
        new_past_key_values: same format, S_new = target_k + keep_n.
        new_patch_coords: list of (B, num_patches, 3), length = target_k + keep_n.
        new_past_positions: (B, (target_k + keep_n) * P, 2) or None.
    """
    sample_k = past_key_values[0][0]
    B, H, S, P, D = sample_k.shape
    num_old = S - keep_n

    if num_old <= target_k:
        return past_key_values, all_patch_coords, past_positions

    target_patch_tokens = target_k * num_patches

    # ---- Gather 3D coords for old frames ----
    old_coords_list = all_patch_coords[:num_old]
    # Each is (B, num_patches, 3); concat along patch dim using batch 0
    old_coords_cat = torch.cat([c[0:1] for c in old_coords_list], dim=1)  # (1, num_old*num_patches, 3)
    coords_flat = old_coords_cat[0]  # (num_old * num_patches, 3)

    # ---- Adaptive voxelization ----
    voxel_indices, num_voxels, voxel_centers = adaptive_voxelize(
        coords_flat, target_patch_tokens
    )

    # ---- Extract old frames' patch positions for position tracking ----
    new_past_positions = None
    old_patch_positions_flat = None
    if past_positions is not None:
        # past_positions: (B, S * P, 2)
        old_positions = past_positions[:, :num_old * P, :]     # (B, num_old * P, 2)
        recent_positions = past_positions[:, num_old * P:, :]  # (B, keep_n * P, 2)

        # Extract only patch token positions (skip special tokens per frame)
        old_pos_reshaped = old_positions.reshape(B, num_old, P, 2)
        old_patch_pos = old_pos_reshaped[:, :, patch_start_idx:, :]  # (B, num_old, num_patches, 2)
        old_patch_positions_flat = old_patch_pos.reshape(B, num_old * num_patches, 2)

    # ---- Compress each layer's KV ----
    # First, run _voxel_keep_recent on layer 0 to get selected_indices
    # (same indices used for all layers since voxelization is shared).
    selected_indices = None

    new_past_key_values = []
    for layer_idx in range(len(past_key_values)):
        k, v = past_key_values[layer_idx]
        # k: (B, H, S, P, D)
        old_k = k[:, :, :num_old, :, :]
        recent_k = k[:, :, num_old:, :, :]
        old_v = v[:, :, :num_old, :, :]
        recent_v = v[:, :, num_old:, :, :]

        # --- Special tokens (camera + register): keep most recent old frame ---
        old_k_special = old_k[:, :, :, :patch_start_idx, :]   # (B, H, num_old, 5, D)
        old_v_special = old_v[:, :, :, :patch_start_idx, :]
        # Keep last old frame's special tokens
        recent_old_k_special = old_k_special[:, :, -1:, :, :]  # (B, H, 1, 5, D)
        recent_old_v_special = old_v_special[:, :, -1:, :, :]
        # Expand to target_k virtual frames
        recent_old_k_special = recent_old_k_special.expand(-1, -1, target_k, -1, -1).contiguous()
        recent_old_v_special = recent_old_v_special.expand(-1, -1, target_k, -1, -1).contiguous()

        # --- Patch tokens: keep most recent per voxel ---
        old_k_patch = old_k[:, :, :, patch_start_idx:, :]  # (B, H, num_old, num_patches, D)
        old_v_patch = old_v[:, :, :, patch_start_idx:, :]
        # Flatten old frames
        old_k_patch_flat = old_k_patch.reshape(B, H, -1, D)  # (B, H, num_old*num_patches, D)
        old_v_patch_flat = old_v_patch.reshape(B, H, -1, D)

        # Keep most recent token per voxel
        comp_k_patch, sel_idx = _voxel_keep_recent(old_k_patch_flat, voxel_indices, num_voxels)
        comp_v_patch, _ = _voxel_keep_recent(old_v_patch_flat, voxel_indices, num_voxels)

        if selected_indices is None:
            selected_indices = sel_idx  # same for all layers

        # Pad or truncate to exact target_patch_tokens
        comp_k_patch = _pad_or_truncate(comp_k_patch, target_patch_tokens, dim=2)
        comp_v_patch = _pad_or_truncate(comp_v_patch, target_patch_tokens, dim=2)

        # Reshape to (B, H, target_k, num_patches, D)
        comp_k_patch = comp_k_patch.reshape(B, H, target_k, num_patches, D)
        comp_v_patch = comp_v_patch.reshape(B, H, target_k, num_patches, D)

        # Combine special + patch → (B, H, target_k, P, D)
        comp_k = torch.cat([recent_old_k_special, comp_k_patch], dim=3)
        comp_v = torch.cat([recent_old_v_special, comp_v_patch], dim=3)

        # Concatenate with recent frames → (B, H, target_k + keep_n, P, D)
        new_k = torch.cat([comp_k, recent_k], dim=2).contiguous()
        new_v = torch.cat([comp_v, recent_v], dim=2).contiguous()

        new_past_key_values.append((new_k, new_v))

    # ---- Build compressed positions ----
    if past_positions is not None and selected_indices is not None:
        # Look up original 2D positions for the kept patch tokens
        # selected_indices: (num_voxels,) indexes into old_patch_positions_flat dim=1
        # old_patch_positions_flat: (B, num_old * num_patches, 2)
        sel_idx_expanded = selected_indices.view(1, -1, 1).expand(B, -1, 2)
        kept_patch_pos = old_patch_positions_flat.gather(1, sel_idx_expanded)  # (B, num_voxels, 2)

        # Pad or truncate to target_patch_tokens
        kept_patch_pos = _pad_or_truncate_2d(kept_patch_pos, target_patch_tokens, dim=1)

        # Reshape to (B, target_k, num_patches, 2)
        kept_patch_pos = kept_patch_pos.reshape(B, target_k, num_patches, 2)

        # Build full positions for virtual frames: special tokens (zeros) + patch positions
        comp_special_pos = torch.zeros(
            B, target_k, patch_start_idx, 2,
            device=past_positions.device, dtype=past_positions.dtype
        )
        comp_frame_pos = torch.cat([comp_special_pos, kept_patch_pos], dim=2)  # (B, target_k, P, 2)
        comp_pos_flat = comp_frame_pos.reshape(B, target_k * P, 2)

        # Concatenate with recent frames' positions
        new_past_positions = torch.cat([comp_pos_flat, recent_positions], dim=1)
    else:
        new_past_positions = None

    # ---- Update coordinate history ----
    # Compressed virtual frames get voxel center coords
    # Pad/truncate centers to target_patch_tokens, then split into target_k chunks
    padded_centers = voxel_centers
    if padded_centers.shape[0] < target_patch_tokens:
        pad_n = target_patch_tokens - padded_centers.shape[0]
        padding = padded_centers[-1:].expand(pad_n, -1)
        padded_centers = torch.cat([padded_centers, padding], dim=0)
    elif padded_centers.shape[0] > target_patch_tokens:
        padded_centers = padded_centers[:target_patch_tokens]

    # Split into target_k groups of num_patches
    padded_centers = padded_centers.reshape(target_k, num_patches, 3)

    new_coords = []
    for i in range(target_k):
        # (1, num_patches, 3) to match the expected (B, num_patches, 3) format
        new_coords.append(padded_centers[i:i + 1].to(old_coords_cat.device))
    # Append recent frames' coords
    for c in all_patch_coords[num_old:]:
        new_coords.append(c)

    return new_past_key_values, new_coords, new_past_positions
