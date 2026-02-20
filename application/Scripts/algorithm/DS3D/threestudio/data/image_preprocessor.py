import os

import torch
import cv2
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from torchvision.transforms import transforms

from threestudio.data.util import pred_bbox, sam_out_nosave, resize_image
from transformers import AutoModelForImageSegmentation

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}

def remove_bg_func(image, net, transform, device):
    image_size = image.size
    input_images = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = net(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image_size)
    image.putalpha(mask)
    return image


def preprocess_image(image: Image.Image, height, width):
    # 转为 numpy 数组
    image = np.array(image)

    # 找出 alpha 通道不为 0 的区域
    alpha = image[..., 3] > 0
    H, W = alpha.shape
    y, x = np.where(alpha)
    y0, y1 = max(y.min() - 1, 0), min(y.max() + 1, H)
    x0, x1 = max(x.min() - 1, 0), min(x.max() + 1, W)

    # 裁剪到实际内容区域
    image_center = image[y0:y1, x0:x1]

    # 按 0.85 * 目标尺寸缩放最长边
    h0, w0, _ = image_center.shape
    if h0 > w0:
        new_h = int(height * 0.8)
        new_w = int(w0 * new_h / h0)
    else:
        new_w = int(width * 0.8)
        new_h = int(h0 * new_w / w0)
    image_center = np.array(
        Image.fromarray(image_center).resize((new_w, new_h), resample=Image.LANCZOS)
    )

    # 在透明背景上居中填充到目标大小
    canvas = np.zeros((height, width, 4), dtype=np.uint8)  # 默认全 0（全透明）
    start_h = (height - new_h) // 2
    start_w = (width - new_w) // 2
    canvas[start_h:start_h + new_h, start_w:start_w + new_w] = image_center

    # 直接用 RGBA 模式保存
    return Image.fromarray(canvas, mode='RGBA')

def image_preprocess(image_path, restore_root, remove_bg=False):
    # image_rgba_PIL = Image.open(image_path)
    image_rgb = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_BGR2RGB)
    # if remove_bg:
    #     birefnet = AutoModelForImageSegmentation.from_pretrained(
    #         "ZhengPeng7/BiRefNet", trust_remote_code=True
    #     )
    #     birefnet.to(DEVICE)
    #     transform_image = transforms.Compose(
    #         [
    #             transforms.Resize((1024, 1024)),
    #             transforms.ToTensor(),
    #             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    #         ]
    #     )
    #     remove_bg_fn = lambda x: remove_bg_func(x, birefnet, transform_image, DEVICE)
    #
    #     image_rgba = remove_bg_fn(image_rgba)
    #
    # bg_color = 0.0
    # image_rgb = image_rgba[:, :, :3]
    # mask = image_rgba[..., 3].astype(np.float32) / 255.0
    # image_rgb = image_rgb * mask[..., None] + bg_color * (1.0 - mask[..., None])

    # estimate depth
    midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
    midas.to(DEVICE)
    midas.eval()
    #
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.dpt_transform
    input_batch = transform(image_rgb).to(DEVICE)
    with torch.no_grad():
        prediction = midas(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_predict = prediction.cpu().numpy()
    #
    # depth_min = depth_predict.min()
    # depth_max = depth_predict.max()
    #
    # max_val = (2 ** (8 * 2)) - 1
    # out = max_val * (depth_predict - depth_min) / (depth_max - depth_min)
    # cv2.imwrite(restore_root + "/origin_depth.png", out.astype("uint16"), [cv2.IMWRITE_PNG_COMPRESSION, 0])
