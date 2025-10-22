import cv2
import sys
from dust3r import Dust3r, ModelType, get_device, calculate_img_size, preprocess


def dust3r_setup(width : int, height : int, device, input_size : int, model_type, conf_threshold : float) -> tuple[Dust3r, int, int]:

  # Calculate the new image size to keep the aspect ratio
  widthD, heightD = calculate_img_size((width, height), input_size)

  # Initialize Dust3r model
  return (Dust3r(model_type, widthD, heightD, symmetric=True, device=device, conf_threshold=conf_threshold), widthD, heightD)

def main():
  
  if len(sys.argv) != 2:
    print("Uso:\n\t" + sys.argv[0] + " <path_to_folder>/<folder>/\ndove folder contiene le cartelle \"visore\" e \"sensore\" che contengono i frame nominati nel seguente modo:\n\t <#frame a 4 cifre>.jpg")  
    exit()

  # Model parameters
  conf_threshold = 3.0
  model_type = ModelType.DUSt3R_ViTLarge_BaseDecoder_512_dpt
  input_size = 224 if model_type == ModelType.DUSt3R_ViTLarge_BaseDecoder_224_linear else 512
  device = get_device() # Cuda or mps if available, otherwise CPU
  
  first_call = True 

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

    cv2.imwrite(f"./preprocessed/visore/{frame:04d}.jpg", preprocess(frameV, width, height, device)[1])
    cv2.imwrite(f"./preprocessed/sensore/{frame:04d}.jpg", preprocess(frameS, width, height, device)[1])

if __name__ == "__main__":
  main()
