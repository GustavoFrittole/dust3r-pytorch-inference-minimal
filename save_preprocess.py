import cv2
import sys
from dust3r import ModelType, get_device,  preprocess
from dust3r_output_saver_and_visualizer import dust3r_setup

def main():

  FRAME_NUMBER = 300
  
  if len(sys.argv) != 2:
    print("Uso:\n\t" + sys.argv[0] + " <path_to_folder>/<folder>/\ndove folder contiene le cartelle \"visore\" e \"sensore\" che contengono i frame nominati nel seguente modo:\n\t <#frame a 4 cifre>.jpg")  
    exit()

  conf_threshold = 3.0
  model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
  input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512
  device = get_device()
  
  first_call = True 

  for frame in range(1, FRAME_NUMBER) :
    print(f"Iterazione numero {frame}")
    img_visore_rel_path = sys.argv[1] + f"visore/{frame:04d}.jpg"
    img_sensore_path = sys.argv[1] + f"sensore/{frame:04d}.jpg"
    #img_depth_path = sys.argv[1] + f"depths/depth_{frame:04d}.png"
    

    frameV = cv2.imread(img_visore_rel_path)
    frameS = cv2.imread(img_sensore_path)
    #depthS = cv2.imread(img_depth_path,  cv2.IMREAD_UNCHANGED)

    if frameV is None or frameS is None :
      break

    if first_call:

      first_call = False
      _, width, height = dust3r_setup(frameS.shape[1], frameS.shape[0], device, input_size, model_type, conf_threshold)
      print(f"---Setup iniziale ---\nDimensioni Dust3r : {width}, {height},\nImmagini usate :" + img_sensore_path +" "+ img_visore_rel_path + f"\nDimensioni originali : {frameS.shape}{frameV.shape}")

    cv2.imwrite(f"./preprocessed/visore/{frame:04d}.jpg", preprocess(frameV, width, height, device)[1])
    cv2.imwrite(f"./preprocessed/sensore/{frame:04d}.jpg", preprocess(frameS, width, height, device)[1])

if __name__ == "__main__":
  main()
