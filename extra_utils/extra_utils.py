import cv2
from dust3r import Dust3r, calculate_img_size
import numpy as np
import matplotlib.pyplot as plot


def dust3r_setup(width : int, height : int, device, input_size : int, model_type, conf_threshold : float) -> tuple[Dust3r, int, int]:

  widthD, heightD = calculate_img_size((width, height), input_size)
  return (Dust3r(model_type, widthD, heightD, symmetric=True, device=device, conf_threshold=conf_threshold), widthD, heightD)

def find_point_matches(output1, output2, conf_threshold) -> tuple[np.ndarray, np.ndarray] :

  from dust3r.extra_utils.geometry import find_reciprocal_matches, xy_grid

  conf_mask_1 = output1.conf_map > conf_threshold
  conf_mask_2 = output2.conf_map > conf_threshold

  pts2d_list_1 = xy_grid(*output1.input.shape[:2][::-1])[conf_mask_1]
  pts2d_list_2 = xy_grid(*output2.input.shape[:2][::-1])[conf_mask_2]

  pts3d_list_1 = output1.pts3d #[conf_mask_1.reshape(-1)]  GIA APPLICATA(?)
  pts3d_list_2 = output2.pts3d #[conf_mask_2.reshape(-1)]

  if pts2d_list_1.shape[0] == 0 or pts2d_list_2.shape[0] == 0 :
    raise ValueError(f"Pixels with confidence > {conf_threshold} :\n\toutput 1 : {pts2d_list_1.shape[0]}\n\toutput 2 : {pts2d_list_2.shape[0]}")
  print(pts2d_list_1.shape)
  print(pts2d_list_2.shape)
  print(pts3d_list_1.shape)
  print(pts3d_list_2.shape)

  reciprocal_in_2, nn2_in_1, num_matches = find_reciprocal_matches(pts3d_list_1, pts3d_list_2)
  print(f'found {num_matches} matches')
  
  matches_im2 = pts2d_list_2[reciprocal_in_2]
  matches_im1 = pts2d_list_1[nn2_in_1][reciprocal_in_2]

  return matches_im1, matches_im2

def create_mask_from_matches(matches : np.ndarray, height : int, width : int) -> np.ndarray:

  mask = np.zeros((height, width), dtype=bool)
  for match in matches:
    mask[match[1]][match[0]] = True
  return mask

def show_maps(title1 : str, title2 : str, map1: np.ndarray, map2: np.ndarray) -> None :

  _, axes = plot.subplots(1,2)
  img = axes[0].imshow(map1, cmap='viridis', aspect='auto')
  axes[0].figure.colorbar(img, ax=axes[0])
  axes[0].set_title(title1)
  img1 = axes[1].imshow(map2, cmap='plasma', aspect='auto')
  axes[1].figure.colorbar(img1, ax=axes[1])
  axes[1].set_title(title2)
  plot.show()

def show_masked_map(map : np.ndarray, mask : np.ndarray) :
  masked_map = np.ma.array(map, mask= ~mask)
  axe = plot.subplot()
  img = axe.imshow(masked_map, cmap='viridis', aspect='auto')
  axe.figure.colorbar(img, ax=axe)
  plot.show()

def save_masked_map(filepath : str, map : np.ndarray, mask : np.ndarray) :

  np.savez(filepath, map=map, mask=mask)
  #loaded = np.load(filepath)
  #show_masked_map(loaded['map'], mask=loaded['mask'])


def rescale_depth(depth1 : np.ndarray, depth2 : np.ndarray, mask2 : np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float32]:
  """
  Il ratio delle depth deve essere lo stesso
  La depth più grande va passata prima (depth1)
  Output : dapth2 scalata alle dimensioni di depth1, la meschera usata per il confronto, il valore mediano dei rapporti tra le depth
  """
  depth2_full = cv2.resize(depth2, (depth1.shape[1], depth1.shape[0]), interpolation=cv2.INTER_NEAREST)

  mask2 = mask2.astype(np.uint8)
  mask2_full = cv2.resize(mask2, (depth1.shape[1], depth1.shape[0]), interpolation=cv2.INTER_NEAREST)
  mask2_full = mask2_full.astype(np.bool)

  mask1 = depth1 != 0
  mask = mask2_full & mask1
  #show_maps("maschera valori\nsensore invalidi", "maschera point match", mask1, mask2_full)

  ratios = depth1[mask]/depth2_full[mask]
  scale = np.median(ratios)
  print(scale)
  return depth2_full, mask, scale

def store_outputs(outputS, outputV, output_dict, frame) -> None :

  output_dict[f"visore{frame:04d}"] = {
          "dimensioni": [outputV.height, outputV.width],
          "posa":outputV.pose.tolist(),
          "intrinsic": outputV.intrinsic.tolist()
      }
      
  output_dict[f"sensore{frame:04d}"] = {
        "dimensioni": [outputS.height, outputS.width],
        "posa":outputS.pose.tolist(),
        "intrinsic": outputS.intrinsic.tolist()
      }

def print_outputs(outputS, outputV) -> None :

  print(outputS.pose)
  print(outputS.intrinsic)
  print(outputV.pose)
  print(outputV.intrinsic)
