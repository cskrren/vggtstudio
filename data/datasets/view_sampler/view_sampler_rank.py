      
from dataclasses import dataclass
from typing import Literal

import torch
import copy
from jaxtyping import Float, Int64
from torch import Tensor
import random
from .view_sampler import ViewSampler

@dataclass
class ViewSamplerRankCfg:
    name: Literal["rank"]
    max_sampled_views: int # max number of sampled views
    min_distance_between_views: int
    max_distance_between_views: int

def rotation_angle(R1, R2):
    # R1 and R2 are 3x3 rotation matrices
    R = R1.T @ R2
    # Numerical stability: clamp values into [-1,1]
    val = (torch.trace(R) - 1) / 2
    val = torch.clamp(val, -1.0, 1.0)
    angle_rad = torch.acos(val)
    angle_deg = angle_rad * 180 / torch.pi  # Convert radians to degrees
    return angle_deg

def extrinsic_distance(extrinsic1, extrinsic2, lambda_t=1.0):
    R1, t1 = extrinsic1[:3, :3], extrinsic1[:3, 3]
    R2, t2 = extrinsic2[:3, :3], extrinsic2[:3, 3]
    rot_diff = rotation_angle(R1, R2) / 180
    
    center_diff = torch.norm(t1 - t2)
    return rot_diff + lambda_t * center_diff

def rotation_angle_batch(R1, R2):
    # R1, R2: shape (N, 3, 3)
    # We want a matrix of rotation angles for all pairs.
    # We'll get R1^T R2 for each pair.
    # Expand dimensions to broadcast: 
    # R1^T: (N,3,3) -> (N,1,3,3)
    # R2: (N,3,3) -> (1,N,3,3)
    R1_t = R1.transpose(-2, -1)[:, None, :, :]  # shape (N,1,3,3)
    R2_b = R2[None, :, :, :]                          # shape (1,N,3,3)
    R_mult = torch.matmul(R1_t, R2_b)  # shape (N,N,3,3)
    # trace(R) for each pair
    trace_vals = R_mult[..., 0, 0] + R_mult[..., 1, 1] + R_mult[..., 2, 2]  # (N,N)
    val = (trace_vals - 1) / 2
    val = torch.clamp(val, -1.0, 1.0)
    angle_rad = torch.acos(val)
    angle_deg = angle_rad * 180 / torch.pi
    return angle_deg / 180.0  # normalized rotation difference

def extrinsic_distance_batch(extrinsics, lambda_t=1.0):
    # extrinsics: (N,4,4)
    # Extract rotation and translation
    R = extrinsics[:, :3, :3]  # (N,3,3)
    t = extrinsics[:, :3, 3]   # (N,3)
    # Compute all pairwise rotation differences
    rot_diff = rotation_angle_batch(R, R)  # (N,N)
    # Compute all pairwise translation differences
    # For t, shape (N,3). We want all pair differences: t[i] - t[j].
    # t_i: (N,1,3), t_j: (1,N,3)
    t_i = t[:, None, :]  # (N,1,3)
    t_j = t[None, :, :]  # (1,N,3)
    trans_diff = torch.norm(t_i - t_j, dim=2)  # (N,N)
    dists = rot_diff + lambda_t * trans_diff
    return dists
    
def compute_ranking(extrinsics, lambda_t=1.0, normalize=True, batched=True):
    
    if normalize:
        extrinsics = copy.deepcopy(extrinsics)
        camera_center = copy.deepcopy(extrinsics[:, :3, 3])
        camera_center_scale = torch.norm(camera_center, dim=1)
        avg_scale = torch.mean(camera_center_scale)
        extrinsics[:, :3, 3] = extrinsics[:, :3, 3] / avg_scale

    if batched:
        dists = extrinsic_distance_batch(extrinsics, lambda_t=lambda_t)
    else:
        N = extrinsics.shape[0]
        dists = torch.zeros((N, N), device=extrinsics.device)
        for i in range(N):
            for j in range(N):
                dists[i,j] = extrinsic_distance(extrinsics[i], extrinsics[j], lambda_t=lambda_t)
    ranking = torch.argsort(dists, dim=1)
    return ranking, dists
    

class ViewSamplerRank(ViewSampler[ViewSamplerRankCfg]):
    
    def sample(
        self,
        scene: str,
        num_sampled_views: int,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
    ) -> Int64[Tensor, " sampled_views"]:  # indices for sampled views
        num_views, _, _ = extrinsics.shape
        # breakpoint()
        extrinsics = extrinsics.clone()
        # Compute the view spacing based on the current global step.
        ranking, dists = compute_ranking(extrinsics, lambda_t=1.0, normalize=True, batched=True)
        reference_view = random.sample(range(num_views), 1)[0]
        
        refview_ranking = ranking[reference_view]
        min_gap, max_gap = self.num_ctxt_gap_mapping[num_sampled_views]

        max_gap = min(max_gap, num_views-1)
        index_left = reference_view
        rightmost_index = random.sample(range(min_gap, max_gap + 1), 1)[0]
        
        index_right = refview_ranking[rightmost_index].item()
        
        middle_indices = refview_ranking[1: rightmost_index].tolist()
        
        # Sample extra views if needed
        extra_views = []
        num_extra_views = num_sampled_views - 2  # subtract left and right views
        if num_extra_views > 0 and middle_indices:
            extra_views = random.sample(middle_indices, min(num_extra_views, len(middle_indices)))
        else:
            extra_views = []
        
        return torch.tensor((index_left, *extra_views, index_right))
    
    @property
    def num_ctxt_gap_mapping(self) -> dict:
        mapping = dict()
        for num_ctxt in range(2, self.cfg.max_sampled_views + 1):
            mapping[num_ctxt] = [max(num_ctxt - 1, min(num_ctxt * 3, self.cfg.min_distance_between_views)), min(max(num_ctxt * 5, num_ctxt ** 2), self.cfg.max_distance_between_views)]
        return mapping

    
