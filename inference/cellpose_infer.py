from src.models.cellpose import models, plot
import cv2


custom_model_path = 'weights/cpsam'
model = models.CellposeModel(gpu=True, use_bfloat16=False, pretrained_model=custom_model_path)
img_ph = cv2.imread('data/B10-1_Ph_T001.tif', cv2.IMREAD_GRAYSCALE)
masks_img = model.eval(img_ph, flow_threshold=0.4, cellprob_threshold=0.0, tile_overlap=0.1)