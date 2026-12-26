"""Strictly train-only interior mid-air ghost-fog pruner for dome/multi-view captures."""
import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError, cKDTree


def extract_train_camera_centers(train_cams):
    """Extract unique 3D camera centers strictly from training cameras."""
    centers = []
    seen_keys = set()
    for cam in train_cams:
        if isinstance(cam, dict):
            if "camera_id" in cam:
                key = ("id", int(cam["camera_id"]))
            elif "cam_id" in cam:
                key = ("id", int(cam["cam_id"]))
            else:
                key = None
            if key is not None and key in seen_keys:
                continue
            cam_obj = cam.get("camera")
            if cam_obj is not None and hasattr(cam_obj, "campos"):
                c = cam_obj.campos.detach().cpu().numpy().reshape(3).astype(np.float64)
            elif "w2c" in cam:
                w2c = np.asarray(cam["w2c"], dtype=np.float64)
                c = np.linalg.inv(w2c)[:3, 3]
            else:
                continue
            if key is not None:
                seen_keys.add(key)
            centers.append(c)
        elif hasattr(cam, "camera_center"):
            c = cam.camera_center.detach().cpu().numpy().reshape(3).astype(np.float64)
            key = tuple(np.round(c, 4).tolist())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            centers.append(c)
    if not centers:
        return np.empty((0, 3), dtype=np.float64)
    # Deduplicate numerically identical centers (multi-timestamp static cameras)
    arr = np.asarray(centers, dtype=np.float64)
    _, uniq_idx = np.unique(np.round(arr, 4), axis=0, return_index=True)
    return arr[np.sort(uniq_idx)]


class TrainOnlyInteriorDefogPruner:
    """Prunes unanchored, puffy, ultra-low-opacity mid-air fog strictly inside the train-camera hull.

    Uses only:
      1) Initial train-only point cloud (e.g. points3D_train.ply) for surface anchoring distance.
      2) 3D convex hull of unique training camera centers to strictly protect outer walls/ceilings.
      3) Per-Gaussian opacity and world scale to protect solid surfaces and thin dynamic limbs.
    """

    def __init__(
        self,
        init_ref_points,
        train_cam_centers,
        device,
        min_mvs_dist=0.35,
        min_scale=0.03,
        max_opacity=0.20,
        hull_margin=0.20,
        max_prune_fraction=0.05,
    ):
        self.min_mvs_dist = float(min_mvs_dist)
        self.min_scale = float(min_scale)
        self.max_opacity = float(max_opacity)
        self.hull_margin = float(hull_margin)
        self.max_prune_fraction = float(max_prune_fraction)
        self.device = torch.device(device)
        self.enabled = False
        self.mvs_tree = None
        self.hull_A = None
        self.hull_b = None

        ref_np = np.asarray(init_ref_points, dtype=np.float32)
        cam_np = np.asarray(train_cam_centers, dtype=np.float64)
        if ref_np.ndim != 2 or ref_np.shape[1] != 3 or len(ref_np) < 4:
            return
        if cam_np.ndim != 2 or cam_np.shape[1] != 3 or len(cam_np) < 4:
            return

        try:
            hull = ConvexHull(cam_np)
        except QhullError:
            return
        if hull.volume <= 1e-6 or len(hull.equations) < 4:
            return

        self.mvs_tree = cKDTree(ref_np)
        # hull.equations: (F, 4) with outward unit normals n and offset d; inside iff n.x + d <= 0
        self.hull_A = torch.tensor(hull.equations[:, :3], dtype=torch.float32, device=self.device)
        self.hull_b = torch.tensor(hull.equations[:, 3], dtype=torch.float32, device=self.device)
        self.enabled = True

    @torch.no_grad()
    def compute_prune_mask(self, xyz, opacity, max_scale):
        n_pts = int(xyz.shape[0])
        if not self.enabled or n_pts == 0:
            return torch.zeros(n_pts, dtype=torch.bool, device=xyz.device)

        op = opacity.reshape(-1)
        sc = max_scale.reshape(-1)
        signed = xyz @ self.hull_A.T + self.hull_b[None, :]
        interior_depth = -signed.max(dim=1).values
        cand_mask = (
            (op < self.max_opacity)
            & (sc > self.min_scale)
            & (interior_depth >= self.hull_margin)
        )
        cand_idx = torch.nonzero(cand_mask, as_tuple=False).flatten()
        if cand_idx.numel() == 0:
            return torch.zeros(n_pts, dtype=torch.bool, device=xyz.device)

        cand_xyz_np = xyz[cand_idx].detach().cpu().numpy().astype(np.float32)
        dm, _ = self.mvs_tree.query(cand_xyz_np, k=1)
        far_local = torch.from_numpy(dm > self.min_mvs_dist).to(device=xyz.device)
        prune_mask = torch.zeros(n_pts, dtype=torch.bool, device=xyz.device)
        if far_local.any():
            prune_mask[cand_idx[far_local]] = True
        return prune_mask

    @torch.no_grad()
    def prune(self, gaussians):
        if not self.enabled:
            return 0
        xyz = gaussians.get_xyz
        n_pts = int(xyz.shape[0])
        if n_pts == 0:
            return 0
        op = gaussians.get_opacity
        max_sc = gaussians.get_scaling.max(dim=1).values
        prune_mask = self.compute_prune_mask(xyz, op, max_sc)
        count = int(prune_mask.sum().item())
        if count == 0:
            return 0
        max_allowed = max(1, int(self.max_prune_fraction * n_pts))
        if count >= n_pts or count > max_allowed:
            return 0
        gaussians.prune_points(prune_mask)
        return count
