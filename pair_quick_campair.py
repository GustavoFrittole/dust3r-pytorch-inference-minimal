from dust3r import Dust3r, ModelType, get_device, calculate_img_size, preprocess
from dust3r.visualization import visualize_output
import cv2
import extra_utils.extra_utils as util
import numpy as np

device = get_device()
conf_threshold = 3.0
model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512

frame2 = cv2.imread("/home/salame/screenshots/camera.png")
frame1 = cv2.imread("/home/salame/screenshots/camera_fissa.png")

width, height = calculate_img_size((frame1.shape[1], frame1.shape[0]), input_size)
dust3r = Dust3r(model_type, width, height, symmetric=True, device=device, conf_threshold=conf_threshold)
output1, output2 = dust3r(frame1, frame2)

util.show_maps("", "", output1.conf_map, output2.conf_map)

try :
  matches1, matches2 = util.find_point_matches(output1, output2, conf_threshold=conf_threshold)
except ValueError as verr :
  print(f"Non ci sono match : {verr}")
  exit()

mask1 = util.create_mask_from_matches(matches1, height, width)
mask2 = util.create_mask_from_matches(matches2, height, width)

_, img1 = preprocess(frame1, width, height, device) 
_, img2 = preprocess(frame2, width, height, device)

img1[mask1] = np.array([255, 0, 0])
img2[mask2] = np.array([255, 0, 0])

util.show_maps("", "", img1,  img2)

#print(f"{mask1.shape}, {mask2.shape}, {frame1.shape}, {frame2.shape}, {output1.input.shape}, {output2.input.shape}, {preprocess(frame1, width, height, device)[1].shape}, {preprocess(frame2, width, height, device)[1].shape}")

# Visualize the output
#visualize_output(output1, output2, visualize_depth=False)
