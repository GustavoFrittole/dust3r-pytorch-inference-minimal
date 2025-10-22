import yaml
import cv2
import sys
from dust3r import Dust3r, ModelType, get_device, calculate_img_size, preprocess
from dust3r.visualization import visualize_output
import numpy as np
import matplotlib.pyplot as plot
from visualize_3dcloud import RRVisualizer
from dust3r import Output


def dust3r_setup(width : int, height : int, device, input_size : int, model_type, conf_threshold : float) -> tuple[Dust3r, int, int]:

  # Calculate the new image size to keep the aspect ratio
  widthD, heightD = calculate_img_size((width, height), input_size)

  # Initialize Dust3r model
  return (Dust3r(model_type, widthD, heightD, symmetric=True, device=device, conf_threshold=conf_threshold), widthD, heightD)

def find_point_matches(outputS, outputV, conf_threshold) -> tuple[np.ndarray, np.ndarray] :

  from dust3r.extra_utils.geometry import find_reciprocal_matches, xy_grid

  conf_mask_S = outputS.conf_map > conf_threshold
  conf_mask_V = outputV.conf_map > conf_threshold

  pts2d_list_S = xy_grid(*outputS.input.shape[:2][::-1])[conf_mask_S]
  pts2d_list_V = xy_grid(*outputV.input.shape[:2][::-1])[conf_mask_V]

  pts3d_list_S = outputS.pts3d #[conf_mask_S.reshape(-1)]  GIA APPLICATA(?)
  pts3d_list_V = outputV.pts3d #[conf_mask_V.reshape(-1)]

  print(pts2d_list_S.shape)
  print(pts2d_list_V.shape)
  print(pts3d_list_S.shape)
  print(pts3d_list_V.shape)

  reciprocal_in_V, nn2_in_S, num_matches = find_reciprocal_matches(pts3d_list_S, pts3d_list_V)
  print(f'found {num_matches} matches')
  
  matches_imV = pts2d_list_V[reciprocal_in_V]
  matches_imS = pts2d_list_S[nn2_in_S][reciprocal_in_V]

  return matches_imS, matches_imV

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


def rescale_depth(depth1 : np.ndarray, depth2 : np.ndarray, mask2 : np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """
  Il ratio delle depth deve essere lo stesso
  La depth più grande va passata prima
  """
  depth2_full = cv2.resize(depth2, (depth1.shape[1], depth1.shape[0]), interpolation=cv2.INTER_NEAREST)

  mask2 = mask2.astype(np.uint8)
  mask2_full = cv2.resize(mask2, (depth1.shape[1], depth1.shape[0]), interpolation=cv2.INTER_NEAREST)
  mask2_full = mask2_full.astype(np.bool)

  mask1 = depth1 != 0
  mask = mask2_full & mask1
  show_maps("maschera valori\nsensore invalidi", "maschera point match", mask1, mask2_full)

  ratios = depth1[mask]/depth2_full[mask]
  scale = np.median(ratios)
  print(scale)
  return depth2_full * scale, mask

def print_depth_comparison(depth1 : np.ndarray, depth2 : np.ndarray) :
  print(depth1)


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

  print(outputV.pose)
  print(outputV.intrinsic)

  print(outputS.pose)
  print(outputS.intrinsic)

def main():
  
  if len(sys.argv) != 3:
    print("Uso:\n\t" + sys.argv[0] + " <path_to_folder>/<folder>/ --save-preprocess | --visualize-output | --save-output \ndove folder contiene le cartelle \"visore\" e \"sensore\" che contengono i frame nominati nel seguente modo:\n\t <#frame a 4 cifre>.jpg")  
    exit()

  # Model parameters
  conf_threshold = 3.0
  model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
  input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512
  device = get_device() # Cuda or mps if available, otherwise CPU
  
  if sys.argv[2] == '--visualize-output' :
    vis = RRVisualizer()
    pass
  first_call = True 
  output_dict = dict()
  are_frames_matched = False

  for frame in range(1,297) :
    print(f"Iterazione numero {frame}")
    img_visore_rel_path = sys.argv[1] + f"visore/{frame:04d}.jpg"
    img_sensore_path = sys.argv[1] + f"sensore/{frame:04d}.jpg"
    img_depth_path = sys.argv[1] + f"depths/depth_{frame:04d}.png"
    

    frameV = cv2.imread(img_visore_rel_path)
    frameS = cv2.imread(img_sensore_path)
    depthS = cv2.imread(img_depth_path,  cv2.IMREAD_UNCHANGED)

    if frameV is None or frameS is None :
      break

    if first_call:

      first_call = False
      dust3r, width, height = dust3r_setup(frameS.shape[1], frameS.shape[0], device, input_size, model_type, conf_threshold)
      print(f"---Setup iniziale ---\nDimensioni Dust3r : {width}, {height},\nImmagini usate :" + img_sensore_path +" "+ img_visore_rel_path + f"\nDimensioni originali : {frameS.shape}{frameV.shape}")

    if sys.argv[2] != '--save-preprocess':

      outputS, outputV = dust3r(frameS, frameV) # Il primo passato va all'origone
      print_outputs(outputS, outputV)
      store_outputs(outputS, outputV, output_dict, frame)

      id = np.eye(outputS.pose.shape[0])
      are_frames_matched = not (np.allclose(outputS.pose, id) and np.allclose(outputV.pose, id))
      
      if are_frames_matched :

        depthSensArr = np.asarray(depthS)
        matchesS, _ = find_point_matches(outputS, outputV, conf_threshold)

        maskMatchS = create_mask_from_matches(matchesS, *outputS.input.shape[0:2])
        scaledDepthOut, mask = rescale_depth(depthSensArr, outputS.depth_map*1000., maskMatchS)

        if sys.argv[2] == '--save-output' :
          save_masked_map(sys.argv[1] + f"dust_match_errors/{frame:04d}.npz", scaledDepthOut - depthSensArr, mask)

      else :

        print("No match for this couple of frames")


    if sys.argv[2] == '--visualize-output' :

      visualize_output(outputV, outputS, visualize_depth=True)
      show_maps("confidence sensore", "confidence visore", outputS.conf_map, outputV.conf_map)

      if are_frames_matched :
        show_masked_map(scaledDepthOut - depthSensArr, mask)
        show_maps("depth sensore", "depth Dust3r", depthSensArr, outputS.depth_map*1000.)
        vis.visualize_3dcloud_from_arr("Dust3r_corrected/pts3d", scaledDepthOut, frameS)
        vis.visualize_3dcloud_from_path("Realsense/pts3d", img_depth_path, img_sensore_path)

      input("Waiting to continue...")


    elif sys.argv[2] == '--save-preprocess' :

        cv2.imwrite(f"./preprocessed/visore/{frame:04d}.jpg", preprocess(frameV, width, height, device)[1])
        cv2.imwrite(f"./preprocessed/sensore/{frame:04d}.jpg", preprocess(frameS, width, height, device)[1])

  if sys.argv[2] == '--save-output' :
    with open("pose_dust3r.yaml", "w") as f:
      yaml.dump(output_dict, f, default_flow_style = None)

    with open("pose_dust3r.yaml") as t:
      y=yaml.safe_load(t)
      print(y + "\nFile salvato")
    

if __name__ == "__main__":
  main()
