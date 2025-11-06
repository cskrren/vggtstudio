import sys

from datasets.base.base_multiview_dataset import BaseMultiViewDataset
import os
import numpy as np
import os.path as osp

from PIL import Image
from tqdm import tqdm
from utils.geometry import se3_inverse
import cv2
import json
from scipy.spatial.transform import Rotation
import time

directions = ["left", "right", "back", "bottom", "front"]

NED_R_cam = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)


class TarTanAirV2Dataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        view_sampler_cfg,
        data_json: str = None,
    ):
        super().__init__(common_conf=common_conf)

        self.dataset_name = "tartanairv2"
        self.data_json = data_json
        self.view_sampler_cfg = view_sampler_cfg
        self.view_sampler = get_view_sampler(self.view_sampler_cfg)
        data_dict = json.load(open(self.data_json, 'r'))
        for scene in data_dict["scenes"]:
            scene_path = os.path.join(data_dict["data_root"], scene)
            diff_dirs = sorted(os.listdir(scene_path))
            for diff in diff_dirs:
                trajectory_ids = sorted(
                    os.listdir(os.path.join(scene_path, diff))
                )
                for trajectory_id in trajectory_ids:
                    for direct in directions:
                        episodes.append((scene_path, diff, trajectory_id, direct))
        
        self.fixed_intrinsic = np.array([
            [320.0, 0, 320.0], 
            [0, 320.0, 320.0], 
            [0, 0, 1]
        ])
        self.scene_ids = {}
        self.scenes = {}
        index = 0
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(self.load_metadata, scene_path, diff, name, direct) for scene_path, diff, name in episodes]
            for future in as_completed(futures):
                scene_id, scene_data = future.result()
                self.scene_ids[index] = scene_id
                self.scenes[scene_id] = scene_data
                index += 1
        
        self.num_scenes = len(self.scene_ids)
        print(f"Scannetpp loaded {self.num_scenes} scenes")


    def load_metadata(self, scene_path, diff, name, direct):            
        scene_id = self.dataset_name + "_" + os.path.basename(scene_path) + "_" + diff + "_" + name + "_" + direct

        if not os.path.exists(f"{scene_path}/cache.npy"):
            with open(f"{scene_path}/depthmaps_80.json") as f:
                depthmaps_80 = json.load(f)
            
            img_dir = os.path.join(
                scene_path, diff, name, f"image_lcam_{direct}"
            )
            depth_dir = os.path.join(
                scene_path diff, name, f"depth_lcam_{direct}"
            )
            pose_txt = os.path.join(
                scene_path, diff, name, f"pose_lcam_{direct}.txt"
            )
            if not (
                os.path.isdir(img_dir)
                and os.path.isdir(depth_dir)
                and os.path.isfile(pose_txt)
            ):
                continue

            img_names = sorted([f for f in os.listdir(img_dir) if f.endswith(f"_{direct}.png")])
            depth_names = sorted([f for f in os.listdir(depth_dir) if f.endswith(f"_{direct}_depth.png")])
            img_paths = np.array([os.path.join(img_dir, f) for f in img_names])
            depth_paths = np.array([os.path.join(depth_dir, f) for f in depth_names])

            pos_id = sorted([
                i for i, depth_path in enumerate(depth_paths) if depth_path not in depthmaps_80
            ])
            num_imgs = len(pos_id)
            if num_imgs == 0:
                continue
            
            img_paths = img_paths[pos_id]
            depth_paths = depth_paths[pos_id]
            poselist = np.loadtxt(pose_txt)[pos_id]
            
            scene_frames = [
                {
                    "image_path": img_paths[i],
                    "depth_path": depth_paths[i],
                    "intrinsics": fixed_intrinsic,
                    "extrinsics": self.pose_to_matrix(poselist[i])
                }
                for i in range(len(img_paths))
            ]
            os.makedirs(os.path.join(scene_path diff, name, "cache"), exist_ok=True)
            np.save(os.path.join(scene_path diff, name, "cache", f"{direct}.npy"), scene_frames)
        else:
            scene_frames = np.load(
                os.path.join(scene_path diff, name, "cache", f"{direct}.npy"), allow_pickle=True
            ).item()
        
        return scene_id, scene_frames

    def read_image(self, image_path):
        image = cv2.imread(image_path, -1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def read_depth(self, depthpath):
        if depthpath.endswith("npy"):
            depth = np.load(depthpath)
        else:
            depth_rgba = cv2.imread(depthpath, cv2.IMREAD_UNCHANGED)
            if depth_rgba is None:
                return None
            depth = self.depth_rgba_float32(depth_rgba)
        return depth

    def depth_rgba_float32(self, depth_rgba):
        depth = depth_rgba.view("<f4")
        return np.squeeze(depth, axis=-1)

    def pose_to_matrix(self, pose):
        """
        Convert 7D pose [x, y, z, qx, qy, qz, qw] to 4x4 transformation matrix.
        """
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix() @ NED_R_cam
        T[:3, 3] = pose[:3]
        return T

    def __len__(self):
        return self.num_scenes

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
            intrinsics.append(intri_opencv)
            cam_points.append(cam_coords_points)
            world_points.append(world_coords_points)
            point_masks.append(point_mask)
            image_paths.append(image_path)
            original_sizes.append(original_size)
        
        batch = {
            "seq_name": seq_name,
            "ids": ids.cpu().numpy(),
            "frame_num": len(extrinsics),
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
            "original_sizes": original_sizes,
        }
        
        return batch