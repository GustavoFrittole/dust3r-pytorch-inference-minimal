import extra_utils.extra_utils as util
import sys, cv2, yaml
import numpy as np
from dust3r import ModelType, get_device
from dust3r.visualization import visualize_output
from visualize_3dcloud import RRVisualizer

def main():

  FRAME_NUMBER = 1200

  if len(sys.argv) != 3:
    print("Uso:\n\t" + sys.argv[0] + " <path_to_folder>/<folder>/ --visualize-output | --save-output \ndove folder contiene le cartelle \"visore\" e \"sensore\" che contengono i frame nominati nel seguente modo:\n\t <#frame a 4 cifre>.jpg")  
    exit()

  path = sys.argv[1]

  conf_threshold = 3.0
  model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
  input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512
  device = get_device() 

  if sys.argv[2] == '--visualize-output' :
    vis = RRVisualizer()
    
  first_call = True 
  output_dict = dict()
  is_matched = False

  for frame in range(1,FRAME_NUMBER) :

    if frame%4 != 0 :
      continue

    print(f"Iterazione numero {frame}")
    img_visore_rel_path = path + f"visore/{frame:04d}.jpg"
    img_sensore_path = path + f"sensore/{frame:04d}.jpg"
    img_depth_path = path + f"depths/depth_{frame:04d}.png"
    
    frameV = cv2.imread(img_visore_rel_path)
    frameS = cv2.imread(img_sensore_path)
    depthS = cv2.imread(img_depth_path,  cv2.IMREAD_UNCHANGED)

    if frameV is None or frameS is None :
      break


    if first_call:

      first_call = False
      dust3r, width, height = util.dust3r_setup(frameS.shape[1], frameS.shape[0], device, input_size, model_type, conf_threshold)
      print(f"---Setup iniziale ---\nDimensioni Dust3r : {width}, {height},\nImmagini usate :" + img_sensore_path +" "+ img_visore_rel_path + f"\nDimensioni originali : {frameS.shape}{frameV.shape}")

    outputS, outputV = dust3r(frameS, frameV) # Il primo passato va all'origone
    util.print_outputs(outputS, outputV)
    util.store_outputs(outputS, outputV, output_dict, frame)

    #id = np.eye(outputS.pose.shape[0])
    #is_matched = not (np.allclose(outputS.pose, id) and np.allclose(outputV.pose, id))

    try :
      matchesS, _ = util.find_point_matches(outputS, outputV, conf_threshold)
      is_matched = True
    except ValueError as verr :
      print(f"Il frame {frame} non ha match : {verr}")
      is_matched = False


    if is_matched :

      depthSensArr = np.asarray(depthS)
      maskMatchS = util.create_mask_from_matches(matchesS, *outputS.input.shape[0:2])

      if sys.argv[2] == '--save-output' :
        util.save_masked_map(f"{path}dust_match_errors_buffer/{frame:04d}.npz", outputS.depth_map*1000., maskMatchS)

    if sys.argv[2] == '--visualize-output' :

      visualize_output(outputV, outputS, visualize_depth=True)
      util.show_maps("confidence sensore", "confidence visore", outputS.conf_map, outputV.conf_map)

      if is_matched :
        scaledDepthOut, mask, scale = util.rescale_depth(depthSensArr, outputS.depth_map*1000., maskMatchS)
        util.show_masked_map(scaledDepthOut*scale - depthSensArr, mask)
        util.show_maps("depth sensore", "depth Dust3r", depthSensArr, outputS.depth_map*1000.)
        vis.visualize_3dcloud_from_arr("Dust3r_corrected/pts3d", scaledDepthOut*scale, frameS)
        vis.visualize_3dcloud_from_path("Realsense/pts3d", img_depth_path, img_sensore_path)

      input("Waiting to continue...")


  if sys.argv[2] == '--save-output' :
    with open("pose_dust3r.yaml", "w") as f:
      yaml.dump(output_dict, f, default_flow_style = None)
    with open("pose_dust3r.yaml") as t:
      y=yaml.safe_load(t)
      print(str(y) + "\nFile salvato")
    

if __name__ == "__main__":
  main()
