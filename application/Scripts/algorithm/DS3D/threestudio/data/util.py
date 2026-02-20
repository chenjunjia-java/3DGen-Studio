import cv2
import torch
import numpy as np
from rembg import remove

def pred_bbox(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    image_nobg = remove(image, alpha_matting=True)
    alpha = np.asarray(image_nobg)[:, :, -1]
    x_nonzero = np.nonzero(alpha.sum(axis=0))
    y_nonzero = np.nonzero(alpha.sum(axis=1))
    x_min = int(x_nonzero[0].min())
    y_min = int(y_nonzero[0].min())
    x_max = int(x_nonzero[0].max())
    y_max = int(y_nonzero[0].max())
    return x_min, y_min, x_max, y_max

def sam_out_nosave(predictor, input_image, *bbox_sliders):
    bbox = np.array(bbox_sliders)
    predictor.set_image(input_image)

    masks_bbox, scores_bbox, logits_bbox = predictor.predict(
        box=bbox, multimask_output=True
    )

    out_image = np.zeros((input_image.shape[0], input_image.shape[1], 4), dtype=np.uint8)
    out_image[:, :, :3] = input_image
    out_image_bbox = out_image.copy()
    out_image_bbox[:, :, 3] = (
        masks_bbox[-1].astype(np.uint8) * 255
    )
    torch.cuda.empty_cache()
    return out_image_bbox, masks_bbox[-1].astype(np.uint8)

def resize_image(input_raw, size):
    h, w = input_raw.shape[:2]
    ratio = size / max(w, h)
    resized_w = int(w * ratio)
    resized_h = int(h * ratio)
    return cv2.resize(input_raw, (resized_w, resized_h), cv2.INTER_LANCZOS4)
