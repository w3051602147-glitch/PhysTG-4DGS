from torch.utils.data import Dataset
import os
from scene.cameras import Camera
import numpy as np
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal, focal2fov
import torch
from utils.camera_utils import loadCam
from utils.graphics_utils import focal2fov
class FourDGSdataset(Dataset):
    def __init__(
        self,
        dataset,
        args,
        dataset_type
    ):
        self.dataset = dataset
        self.args = args
        self.dataset_type=dataset_type
    def __getitem__(self, index):
        # breakpoint()

        if self.dataset_type != "PanopticSports":
            valid_mask = None
            render_width = render_height = observation_grid = projection_signature = None
            ground_truth_path = None
            observation_width = observation_height = None
            try:
                image, w2c, time = self.dataset[index]
                R,T = w2c
                FovX = focal2fov(self.dataset.focal[0], image.shape[2])
                FovY = focal2fov(self.dataset.focal[0], image.shape[1])
                mask=None
                if self.dataset_type == "dynerf":
                    source_path = self.dataset.image_paths[index]
                    source_camera = os.path.basename(os.path.dirname(os.path.dirname(source_path)))
                    source_frame = os.path.splitext(os.path.basename(source_path))[0]
                    image_name = "{}_{}".format(source_camera, source_frame)
                else:
                    image_name = "{}".format(index)
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                time = caminfo.time
    
                mask = caminfo.mask
                valid_mask = getattr(caminfo, "valid_mask", None)
                render_width = getattr(caminfo, "render_width", None)
                render_height = getattr(caminfo, "render_height", None)
                observation_grid = getattr(caminfo, "observation_grid", None)
                projection_signature = getattr(caminfo, "projection_signature", None)
                observation_width = int(caminfo.width)
                observation_height = int(caminfo.height)
                if caminfo.image_path and caminfo.image_name:
                    ground_truth_path = os.path.join(caminfo.image_path, caminfo.image_name)
            return Camera(colmap_id=index,R=R,T=T,FoVx=FovX,FoVy=FovY,image=image,gt_alpha_mask=None,
                              image_name=(caminfo.image_name if self.dataset_type != "dynerf" else image_name),
                              uid=index,data_device=torch.device("cuda"),time=time,
                              mask=mask, valid_mask=valid_mask, render_width=render_width,
                              render_height=render_height, observation_grid=observation_grid,
                              projection_signature=projection_signature,
                              observation_width=observation_width, observation_height=observation_height,
                              ground_truth_path=ground_truth_path)
        else:
            return self.dataset[index]
    def __len__(self):
        
        return len(self.dataset)
