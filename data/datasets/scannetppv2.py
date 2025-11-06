# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import torch
import gzip
import json
import os.path as osp
import os
import logging
import open3d as o3d
import cv2
import random
import numpy as np

from concurrent.futures import ThreadPoolExecutor, as_completed

from data.datasets.view_sampler import get_view_sampler
from data.dataset_util import *
from data.base_dataset import BaseDataset
from models.vggt.utils.geometry import closed_form_inverse_se3

from plyfile import PlyData, PlyElement

def storePly(path, xyz, rgb, normal):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normal, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

class ScannetppV2Dataset(BaseDataset):

    def __init__(
        self,
        common_conf,
        view_sampler_cfg,
        data_json: str = None,
    ):
        super().__init__(common_conf=common_conf)
        self.debug = common_conf.debug
        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.load_depth = common_conf.load_depth
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.dataset_name = "scannetppv2"
        self.data_json = data_json
        self.view_sampler_cfg = view_sampler_cfg
        self.view_sampler = get_view_sampler(self.view_sampler_cfg)
        data_dict = json.load(open(self.data_json, 'r'))

        self.scene_ids = {}
        self.scenes = {}
        index = 0
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(self.load_metadata, os.path.join(data_dict["data_root"], scene)) for scene in data_dict["scenes"]]
            for future in as_completed(futures):
                scene_id, scene_frames = future.result()
                self.scene_ids[index] = scene_id
                self.scenes[scene_id] = scene_frames
                index += 1
        
        self.num_scenes = len(self.scene_ids)
        self.len_train = self.num_scenes
        print(f"scannetppv2 loaded {self.num_scenes} scenes")

    def load_metadata(self, scene_path):
        scene_id = self.dataset_name + "_" + os.path.basename(scene_path)
        
        metadata_path = os.path.join(scene_path, "scene_metadata.npz")
        metadata = np.load(metadata_path, allow_pickle=True)
        intrinsics = metadata["intrinsics"]
        trajectories = metadata["trajectories"]
        images = metadata["images"]

        scene_id = scene_path.split("/")[-1].split(".")[0]
        scene_frames = [
            {
                "image_path": os.path.join(scene_path, "images", images[i].split(".")[0] + ".jpg"),
                "depth_path": os.path.join(scene_path, "depth", images[i].split(".")[0] + ".png"),
                "intrinsics": intrinsics[i],
                "extrinsics": trajectories[i],
            }
            for i in range(len(images)) # if os.path.exists(os.path.join(scene_path, "images", images[i].split(".")[0] + ".jpg"))
        ]
        scene_frames.sort(key=lambda x: x["image_path"])  # sort by image path to ensure correct order
        return scene_id, scene_frames

    def read_image(self, image_path):
        image = cv2.imread(image_path, -1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def read_depth(self, depth_path):
        if depth_path.endswith(".npy"):
            depth = np.load(depth_path, allow_pickle=True) / 1000.0
        else:
            depth = 1.0 * cv2.imread(depth_path, -1) / 1000.0
        if len(depth.shape) == 3:
            depth = depth[:, :, 0]
        return depth

    def read_normal(self, normal_path):
        if normal_path.endswith(".npy"):
            normal = np.load(normal_path, allow_pickle=True) 
        else:
            normal = cv2.imread(normal_path, -1)
        return normal

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:

        if seq_name is None:
            if seq_index is None:
                seq_index = random.randint(0, self.num_scenes - 1)
            seq_name = self.scene_ids[seq_index]
        example = self.scenes[seq_name]
        
        target_image_shape = self.get_target_shape(aspect_ratio)
        allextrs = [frame["extrinsics"] for frame in example]
        allextrs = torch.tensor(np.array(allextrs), dtype=torch.float32)
        allintrs = [frame["intrinsics"] for frame in example]
        allintrs = torch.tensor(np.array(allintrs), dtype=torch.float32)

        try:
            ids = self.view_sampler.sample(
                seq_name,
                img_per_seq,
                allextrs,
                allintrs,
            )
        except ValueError:
            # Skip because the example doesn't have enough frames.
            raise Exception("Not enough frames")

        images = []
        depths = []
        depths = []
        cam_points = []
        world_points = []
        point_masks = []
        extrinsics = []
        camera_poses = []
        intrinsics = []
        image_paths = []
        original_sizes = []
        for i in ids:
            frame = example[i]
            image_path = frame["image_path"]
            filepath = os.path.basename(image_path)
            image = self.read_image(image_path)
            
            depth_path = frame["depth_path"]
            depth_map = self.read_depth(depth_path)
      
            original_size = np.array(image.shape[:2])
            extri_opencv = allextrs[i].unsqueeze(0).cpu().numpy()
            extri_opencv = closed_form_inverse_se3(extri_opencv)[0]
            intri_opencv = allintrs[i].cpu().numpy()
            
            (
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                world_coords_points,
                cam_coords_points,
                point_mask,
                cam_to_world_extrinsic,
                _,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
                filepath=filepath,
            )

            images.append(image)
            depths.append(depth_map)
            extrinsics.append(extri_opencv)
            camera_poses.append(cam_to_world_extrinsic)
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            image_paths.append(image_path)
            original_sizes.append(original_size)
        
        # xyz = np.concatenate(world_points, 0).reshape(-1, 3)
        # rgb = np.concatenate(images, 0).reshape(-1, 3) * 255
        # normal = np.zeros_like(rgb)
        # storePly('1.ply', xyz[::10], rgb[::10], normal[::10])
        batch = {
            "seq_name": seq_name,
            "ids": ids.cpu().numpy(),
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "camera_poses": camera_poses,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        
        return batch