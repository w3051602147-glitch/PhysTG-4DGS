import warnings

warnings.filterwarnings("ignore")

import json
import os
import random

import numpy as np
import torch
from PIL import Image
import math
from tqdm import tqdm
from scene.utils import Camera
from typing import NamedTuple
from torch.utils.data import Dataset
from utils.general_utils import PILtoTorch
# from scene.dataset_readers import 
import torch.nn.functional as F
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
from utils.pose_utils import smooth_camera_poses
class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    time : float
    mask: np.array
    valid_mask: object = None
    render_width: object = None
    render_height: object = None
    observation_grid: object = None
    projection_signature: object = None


class Load_hyper_data(Dataset):
    def __init__(self, 
                 datadir, 
                 ratio=1.0,
                 use_bg_points=False,
                  split="train", camera_model="legacy"
                 ):
        
        from .utils import Camera
        datadir = os.path.expanduser(datadir)
        self.datadir = datadir
        with open(f'{datadir}/scene.json', 'r') as f:
            scene_json = json.load(f)
        with open(f'{datadir}/metadata.json', 'r') as f:
            meta_json = json.load(f)
        with open(f'{datadir}/dataset.json', 'r') as f:
            dataset_json = json.load(f)

        self.near = scene_json['near']
        self.far = scene_json['far']
        self.coord_scale = scene_json['scale']
        self.scene_center = scene_json['center']

        self.all_img = dataset_json['ids']
        self.val_id = dataset_json['val_ids']
        self.split = split
        if camera_model not in ("legacy", "pinhole_r1", "rectified_v2", "raw_distorted_v3"):
            raise ValueError("unsupported HyperNeRF camera model")
        self.camera_model = camera_model
        self.projection_cache = {}
        if len(self.val_id) == 0:
            self.i_train = np.array([i for i in np.arange(len(self.all_img)) if
                            (i%4 == 0)])
            self.i_test = self.i_train+2
            self.i_test = self.i_test[:-1,]
        else:
            self.train_id = dataset_json['train_ids']
            self.i_test = []
            self.i_train = []
            for i in range(len(self.all_img)):
                id = self.all_img[i]
                if id in self.val_id:
                    self.i_test.append(i)
                if id in self.train_id:
                    self.i_train.append(i)

        self.all_cam = [meta_json[i]['camera_id'] for i in self.all_img]
        self.all_time = [meta_json[i]['warp_id'] for i in self.all_img]
        max_time = max(self.all_time)
        self.all_time = [meta_json[i]['warp_id']/max_time for i in self.all_img]
        self.selected_time = set(self.all_time)
        self.ratio = ratio
        self.max_time = max(self.all_time)
        self.min_time = min(self.all_time)
        self.i_video = [i for i in range(len(self.all_img))]
        self.i_video.sort()
        self.all_cam_params = []
        for im in self.all_img:
            camera = Camera.from_json(f'{datadir}/camera/{im}.json')

            self.all_cam_params.append(camera)
        self.all_img_origin = self.all_img
        self.all_depth = [f'{datadir}/depth/{int(1/ratio)}x/{i}.npy' for i in self.all_img]

        self.all_img = [f'{datadir}/rgb/{int(1/ratio)}x/{i}.png' for i in self.all_img]

        self.h = int(round(self.all_cam_params[0].image_shape[0] * self.ratio))
        self.w = int(round(self.all_cam_params[0].image_shape[1] * self.ratio))
        self.image_one_height = self.h
        self.image_one_width = self.w
        self.map = {}
        self.image_one_torch = torch.zeros((3, self.image_one_height, self.image_one_width), dtype=torch.float32)
        if os.path.exists(os.path.join(datadir,"covisible")):
            self.image_mask = [f'{datadir}/covisible/{int(2)}x/val/{i}.png' for i in self.all_img_origin]
        else:
            self.image_mask = None
        
        # self.generate_video_path()
        # self.i_test
    def generate_video_path(self):
        
        self.select_video_cams = [item for i, item in enumerate(self.all_cam_params) if i % 1 == 0 ]
        self.video_path, self.video_time = smooth_camera_poses(self.select_video_cams,10)
        # breakpoint()
        self.video_path = self.video_path[:500]
        self.video_time = self.video_time[:500]
        # breakpoint()
    def __getitem__(self, index):
        if self.split == "train":
            return self.load_raw(self.i_train[index], load_image=True)
 
        elif self.split == "test":
            return self.load_raw(self.i_test[index], load_image=False)
        elif self.split == "video":
            return self.load_raw(index, load_image=False)
    def __len__(self):
        if self.split == "train":
            return len(self.i_train)
        elif self.split == "test":
            return len(self.i_test)
        elif self.split == "video":
            return len(self.i_test)
            # return len(self.video_v2)
    def load_video(self, idx):
        if idx in self.map.keys():
            return self.map[idx]
        camera = self.all_cam_params[idx]
        w = self.image_one_width
        h = self.image_one_height
        time = self.video_time[idx]
        R = camera.orientation.T
        T = - camera.position @ R
        FovY = focal2fov(camera.focal_length, self.h)
        FovX = focal2fov(camera.focal_length, self.w)
        image_path = "/".join(self.all_img[idx].split("/")[:-1])
        image_name = self.all_img[idx].split("/")[-1]
        caminfo = CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=self.image_one_torch,
                              image_path=image_path, image_name=image_name, width=w, height=h, time=time, mask=None
                              )
        self.map[idx] = caminfo
        return caminfo  
    def load_raw(self, idx, load_image=True):
        if idx in self.map.keys():
            return self.map[idx]
        camera = self.all_cam_params[idx]
        image = Image.open(self.all_img[idx]) if load_image else None
        if image is None:
            h = int(round(camera.image_shape[0] * self.ratio))
            w = int(round(camera.image_shape[1] * self.ratio))
        else:
            w, h = image.size
        calibrated_k = None
        rectification_valid = None
        render_width = None
        render_height = None
        observation_grid = None
        projection_signature = None
        if self.camera_model == "rectified_v2":
            from utils.hyper_geometry import calibration, rectify
            k, distortion, _ = calibration(self.datadir, self.all_img_origin[idx], factor=1/self.ratio)
            if load_image:
                array, calibrated_k, rectification_valid = rectify(np.array(image), k, distortion)
                image = Image.fromarray(array)
            else:
                _, calibrated_k, rectification_valid = rectify(np.zeros((h, w), dtype=np.uint8), k, distortion)
        elif self.camera_model == "raw_distorted_v3":
            from utils.hyper_geometry import calibration, raw_observation_projection
            k, distortion, _ = calibration(self.datadir, self.all_img_origin[idx], factor=1/self.ratio)
            cache_key = (h, w, *np.round(k.reshape(-1), 7), *np.round(distortion, 7))
            if cache_key not in self.projection_cache:
                projection = raw_observation_projection(k, distortion, h, w)
                self.projection_cache[cache_key] = projection
                print("Raw observation projection: {}".format(projection[3]))
            calibrated_k, observation_grid, projection_signature, _ = self.projection_cache[cache_key]
            render_width = int(2*calibrated_k[0, 2] + 1)
            render_height = int(2*calibrated_k[1, 2] + 1)
        if image is not None:
            image = PILtoTorch(image,None)
            image = image.to(torch.float32)[:3,:,:]
        time = self.all_time[idx]
        R = camera.orientation.T
        T = - camera.position @ R
        if self.camera_model == "pinhole_r1":
            FovY = focal2fov(camera.focal_length, camera.image_shape[0])
            FovX = focal2fov(camera.focal_length, camera.image_shape[1])
        else:
            FovY = focal2fov(camera.focal_length, self.h)
            FovX = focal2fov(camera.focal_length, self.w)
        if calibrated_k is not None:
            FovX = focal2fov(calibrated_k[0, 0], render_width or w)
            FovY = focal2fov(calibrated_k[1, 1], render_height or h)
        image_path = "/".join(self.all_img[idx].split("/")[:-1])
        image_name = self.all_img[idx].split("/")[-1]
        if load_image and self.image_mask is not None and self.split == "test":
            mask = Image.open(self.image_mask[idx])
            mask = PILtoTorch(mask,None)
            mask = mask.to(torch.float32)[0:1,:,:]

            mask = F.interpolate(mask.unsqueeze(0), size=[self.h, self.w], mode='bilinear', align_corners=False).squeeze(0)
        else:
            mask = None

        if mask is not None and self.camera_model == "rectified_v2":
            from utils.hyper_geometry import rectify
            mask_array = mask.squeeze(0).numpy()
            if mask_array.shape != (h, w):
                import cv2
                mask_array = cv2.resize(mask_array, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_array, _, _ = rectify(mask_array, k, distortion, interpolation=0)
            mask = torch.from_numpy(mask_array).unsqueeze(0)

        
        caminfo = CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                              image_path=image_path, image_name=image_name, width=w, height=h, time=time, mask=mask,
                              valid_mask=None if rectification_valid is None else torch.from_numpy(rectification_valid).unsqueeze(0),
                              render_width=render_width, render_height=render_height,
                              observation_grid=observation_grid, projection_signature=projection_signature
                              )
        self.map[idx] = caminfo
        return caminfo  

        
def format_hyper_data(data_class, split):
    if split == "train":
        data_idx = data_class.i_train
    elif split == "test":
        data_idx = data_class.i_test
    # dataset = data_class.copy()
    # dataset.mode = split
    cam_infos = []
    for uid, index in tqdm(enumerate(data_idx)):
        camera = data_class.all_cam_params[index]
        # image = Image.open(data_class.all_img[index])
        # image = PILtoTorch(image,None)
        time = data_class.all_time[index]
        R = camera.orientation.T
        T = - camera.position @ R
        FovY = focal2fov(camera.focal_length, data_class.h)
        FovX = focal2fov(camera.focal_length, data_class.w)
        image_path = "/".join(data_class.all_img[index].split("/")[:-1])
        image_name = data_class.all_img[index].split("/")[-1]
        
        if data_class.image_mask is not None and data_class.split == "test":
            mask = Image.open(data_class.image_mask[index])
            mask = PILtoTorch(mask,None)
            
            mask = mask.to(torch.float32)[0:1,:,:]
            
        
        else:
            mask = None
        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=None,
                              image_path=image_path, image_name=image_name, width=int(data_class.w), 
                              height=int(data_class.h), time=time, mask=mask
                              )
        cam_infos.append(cam_info)
    return cam_infos
