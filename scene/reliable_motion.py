"""Time-dependent, topology-independent trajectory prior for TG-4DGS Paradigm B."""
import numpy as np
import torch
from torch import nn

from utils.dynerf_geometry import DYNERF_CAMERA_MODEL
from utils.hyper_geometry import CAMERA_MODEL
from utils.panoptic_geometry import PANOPTIC_CAMERA_MODEL


V2_CAMERA_MODELS = {CAMERA_MODEL, PANOPTIC_CAMERA_MODEL, DYNERF_CAMERA_MODEL}


def validate_train_only_frame_ids(train_ids, prior_frame_ids):
    train_ids = [str(value) for value in train_ids]
    prior_frame_ids = [str(value) for value in prior_frame_ids]
    if not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("dataset train_ids must be non-empty and unique")
    if len(prior_frame_ids) != len(set(prior_frame_ids)) or set(prior_frame_ids) != set(train_ids):
        missing = sorted(set(train_ids) - set(prior_frame_ids))
        unexpected = sorted(set(prior_frame_ids) - set(train_ids))
        duplicate_count = len(prior_frame_ids) - len(set(prior_frame_ids))
        raise ValueError(
            "HyperNeRF motion prior must contain exactly dataset train_ids; "
            "duplicates={}, missing={}, non-training={}. Regenerate it with the "
            "train-only TAPIP pipeline.".format(duplicate_count, missing[:8], unexpected[:8]))


class ReliableMotionPrior(nn.Module):
    def __init__(self):
        super().__init__()
        for name, value in dict(points=torch.empty(0, 0, 3), quality=torch.empty(0, 0),
                                times=torch.empty(0), sources=torch.empty(0, dtype=torch.long),
                                labels=torch.empty(0, dtype=torch.long),
                                reference=torch.tensor(0, dtype=torch.long),
                                radius=torch.tensor(.02), tolerance=torch.tensor(.01),
                                neighbor_count=torch.tensor(8, dtype=torch.long),
                                indices=torch.empty(0, 0, dtype=torch.long),
                                base=torch.empty(0, 0), anchors=torch.empty(0, 3),
                                agreement=torch.empty(0, 0)).items():
            self.register_buffer(name, value)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for name in self._buffers:
            if prefix + name in state_dict:
                self._buffers[name] = torch.empty_like(state_dict[prefix + name], device=self.radius.device)
        super()._load_from_state_dict(state_dict, prefix, *args)

    @property
    def reference_index(self):
        return int(self.reference.item())

    @property
    def reference_points(self):
        return self.points[self.reference_index]

    @torch.no_grad()
    def load_tracks(self, path, radius, tolerance, k=8):
        if radius <= 0 or tolerance <= 0 or k < 1:
            raise ValueError("association radius, tolerance and k must be positive")
        with np.load(path, allow_pickle=False) as data:
            required = ("points_world", "geometric_confidence", "visible", "model_times",
                        "source_camera", "reference_index", "camera_model")
            missing = [name for name in required if name not in data]
            if missing:
                raise ValueError("fusion v2 track file is missing: " + ", ".join(missing))
            camera_model = str(data["camera_model"].item())
            if camera_model not in V2_CAMERA_MODELS:
                raise ValueError("track and rendering camera conventions differ; regenerate v2 inputs/tracks")
            points = np.asarray(data["points_world"], np.float32)
            confidence = np.asarray(data["geometric_confidence"], np.float32)
            visible = np.asarray(data["visible"], bool)
            times = np.asarray(data["model_times"], np.float32)
            sources = np.asarray(data["source_camera"], np.int64)
            labels = np.asarray(data["reference_component"], np.int64) if "reference_component" in data else np.full(points.shape[1], -1)
            ref = int(data["reference_index"].item())
        if (points.ndim != 3 or points.shape[-1] != 3 or confidence.shape != points.shape[:2]
                or visible.shape != confidence.shape or times.shape != (len(points),)
                or sources.shape != (points.shape[1],) or labels.shape != sources.shape or not 0 <= ref < len(points)
                or not np.isfinite(points).all() or not np.isfinite(confidence).all()
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
                or np.any(confidence < 0) or np.any(confidence > 1)
                or np.any(confidence[~visible] != 0) or np.any(sources < 0)):
            raise ValueError("invalid v2 track arrays")
        device = self.radius.device
        self.points = torch.as_tensor(points, device=device)
        self.quality = torch.as_tensor(np.clip(confidence, 0, 1)*visible, device=device)
        self.times = torch.as_tensor(times, device=device)
        self.sources = torch.as_tensor(sources, device=device)
        self.labels = torch.as_tensor(labels, device=device)
        self.reference.fill_(ref)
        self.radius.fill_(radius)
        self.tolerance.fill_(tolerance)
        self.neighbor_count.fill_(k)
        self.anchors = self.points.new_empty(0, 3)
        return self

    @torch.no_grad()
    def associate(self, xyz, chunk_size=1024):
        if not self.points.numel():
            raise RuntimeError("v2 motion prior has not been populated")
        if not len(xyz):
            self.indices = torch.empty((0, 1), dtype=torch.long, device=xyz.device)
            self.base = self.agreement = xyz.new_zeros(0, 1)
            self.anchors = xyz.detach().clone()
            return
        valid = torch.nonzero(self.quality[self.reference_index] > 0, as_tuple=False).flatten()
        # Empty support is a valid fallback to ordinary image-based deformation.
        if not valid.numel():
            self.indices = torch.zeros((len(xyz), 1), dtype=torch.long, device=xyz.device)
            self.base = xyz.new_zeros(len(xyz), 1)
            self.agreement = torch.ones_like(self.base)
            self.anchors = xyz.detach().clone()
            return
        k = min(int(self.neighbor_count.item()), len(valid))
        all_ids, all_base, all_agreement = [], [], []
        sample_times = torch.linspace(0, len(self.times)-1, min(16, len(self.times)), device=xyz.device).long().unique()
        displacement = self.points[sample_times] - self.reference_points[None]
        q = self.quality[sample_times]
        for start in range(0, len(xyz), chunk_size):
            distances = torch.cdist(xyz[start:start+chunk_size].float(), self.reference_points[valid].float())
            distance, local = distances.topk(k, largest=False, sorted=True)
            ids = valid[local]
            base = torch.exp(-distance.square() / (2*(self.radius*.5).square())) * (distance <= self.radius)
            # Closest reliable trajectory defines a motion component. Do not
            # average across a foreground/background boundary merely because
            # reference positions happen to be close.
            anchor = (base * self.quality[self.reference_index][ids]).argmax(-1)
            anchor_ids = ids.gather(1, anchor[:, None])
            delta = displacement[:, ids] - displacement[:, anchor_ids]
            common = (q[:, ids] > 0) & (q[:, anchor_ids] > 0)
            mismatch = (delta.square().sum(-1).sqrt() > self.tolerance) & common
            observed = common.sum(0)
            agreement = 1 - mismatch.sum(0).float() / observed.clamp_min(1)
            compatible = (agreement >= .9) & (observed > 0)
            anchor_labels = self.labels[anchor_ids]
            labels = self.labels[ids]
            compatible &= ((labels < 0) | (anchor_labels < 0) | (labels == anchor_labels))
            # Retain the conflict mass to reduce confidence, instead of
            # silently renormalizing the surviving neighbor to certainty.
            all_ids.append(ids)
            all_base.append(base)
            all_agreement.append(compatible.to(base.dtype))
        self.indices = torch.cat(all_ids)
        self.base = torch.cat(all_base)
        self.agreement = torch.cat(all_agreement)
        self.anchors = xyz.detach().clone()

    @torch.no_grad()
    def ensure_associated(self, xyz, force=False):
        changed = self.anchors.shape != xyz.shape
        if not changed and len(xyz):
            changed = bool(((self.anchors - xyz.detach()).square().sum(-1).max() > (self.radius*.1).square()).item())
        if force or changed:
            self.associate(xyz.detach())

    def _at_time(self, time):
        t = torch.as_tensor(time, device=self.times.device).reshape(-1)
        if t.numel() > 1 and not torch.allclose(t, t[:1].expand_as(t)):
            raise ValueError("one motion query must use one frame time")
        value = t[0]
        if value < self.times[0] or value > self.times[-1]:
            return self.points[0], torch.zeros_like(self.quality[0])
        right = int(torch.searchsorted(self.times, value).item())
        if torch.isclose(self.times[right], value, atol=1e-6, rtol=0):
            return self.points[right], self.quality[right]
        left = right-1
        fraction = (value-self.times[left]) / (self.times[right]-self.times[left])
        return torch.lerp(self.points[left], self.points[right], fraction), torch.minimum(self.quality[left], self.quality[right])

    @torch.no_grad()
    def targets(self, time, gaussian_indices=None):
        ids, base, compatible = self.indices, self.base, self.agreement
        if gaussian_indices is not None:
            ids, base, compatible = ids[gaussian_indices], base[gaussian_indices], compatible[gaussian_indices]
        points, quality = self._at_time(time)
        displacement = points[ids] - self.reference_points[ids]
        weight = base * torch.minimum(self.quality[self.reference_index][ids], quality[ids]) * compatible
        anchor = weight.argmax(-1)
        anchor_disp = displacement.gather(1, anchor[:, None, None].expand(-1, 1, 3))
        agrees_now = (displacement-anchor_disp).square().sum(-1) <= self.tolerance.square()
        weight = weight * agrees_now
        target = (displacement*weight[..., None]).sum(1) / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        confidence = (weight.sum(-1, keepdim=True) / base.sum(-1, keepdim=True).clamp_min(1e-8)) * base.max(-1, keepdim=True).values
        return target, confidence.clamp(0, 1)

    @torch.no_grad()
    def supported_gaussians(self, time):
        return torch.nonzero(self.targets(time)[1][:, 0] > 1e-6, as_tuple=False).flatten()


def confidence_huber(prediction, target, confidence, delta=.01):
    """Fixed sample denominator: low confidence reduces absolute loss strength."""
    error = torch.nn.functional.smooth_l1_loss(prediction, target, beta=delta, reduction="none").mean(-1, keepdim=True)
    return (error * confidence).mean()
