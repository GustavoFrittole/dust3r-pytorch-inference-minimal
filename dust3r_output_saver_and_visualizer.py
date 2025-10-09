import yaml
import cv2
import sys

from dust3r import Dust3r, ModelType, get_device, calculate_img_size, preprocess
from dust3r.visualization import visualize_output
import numpy as np

if __name__ == "__main__":
  
  if len(sys.argv) != 3:
    print("Uso:\n\t" + sys.argv[0] +  " <path_to_folder>/<folder>/ 0 | 1 \ndove folder contiene le cartelle \"visore\" e \"sensore\" che contengono i frame nominati nel seguente modo:\n\t <#frame a 4 cifre>.jpg")  
    exit()

  np.set_printoptions(threshold=sys.maxsize)

  device = get_device() # Cuda or mps if available, otherwise CPU

  # Model parameters
  conf_threshold = 3.0
  model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
  input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512


  first_call = True 
  output_dict = dict()

  for x in range(1,297) :
    print(x)
    img_visore_rel_path = sys.argv[1] + f"visore/{x:04d}.jpg"
    img_sensore_path = sys.argv[1] + f"sensore/{x:04d}.jpg"

    frameV = cv2.imread(img_visore_rel_path)
    frameS = cv2.imread(img_sensore_path)

    if(frameV is None or frameS is None):
      break

    if first_call:
      first_call = False

      # Calculate the new image size to keep the aspect ratio
      width, height = calculate_img_size((frameV.shape[1], frameV.shape[0]), input_size)
      print(f"ho {width}, {height}, " + img_sensore_path +" "+ img_visore_rel_path + f"\n {frameS.shape}{frameV.shape}")

      # Initialize Dust3r model
      dust3r = Dust3r(model_type, width, height, symmetric=True, device=device, conf_threshold=conf_threshold)

      print("First call setup done.")

    if sys.argv[2] != '2':

      outputV, outputS = dust3r(frameV, frameS)

      print(outputV.pose)
      print(outputV.intrinsic)

      print(outputS.pose)
      print(outputS.intrinsic)

      output_dict[f"visore{x:04d}"] = {
              "dimensioni": [outputV.height, outputV.width],
              "posa":outputV.pose.tolist(),
              "intrinsic": outputV.intrinsic.tolist()
          }
          
      output_dict[f"sensore{x:04d}"] = {
            "dimensioni": [outputS.height, outputS.width],
            "posa":outputS.pose.tolist(),
            "intrinsic": outputS.intrinsic.tolist()
          }

    if sys.argv[2] == '1' :

        visualize_output(outputV, outputS, visualize_depth=True)
        input("Press Enter to continue...")

    elif sys.argv[2] == '2' :

        cv2.imwrite(f"./preprocessed/visore/{x:04d}.jpg", preprocess(frameV, width, height, device)[1])
        cv2.imwrite(f"./preprocessed/sensore/{x:04d}.jpg", preprocess(frameS, width, height, device)[1])

  print(output_dict)  
  
  if sys.argv[2] == '0' :
    with open("pose_dust3r.yaml", "w") as f:
      yaml.dump(output_dict, f, default_flow_style = None)

    with open("pose_dust3r.yaml") as t:
      y=yaml.safe_load(t)

    print(y)

  # Visualize the output
  #visualize_output(outputV, outputS, visualize_depth=False)
