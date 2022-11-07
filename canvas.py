import cv2
import numpy as np

class Calib:
    def __init__(self):
        self.roiImage = None
        self.topleft = None
        self.horizontalEdgeImage = None
    
    def setRoiImage(self, img:np.ndarray, topleft:tuple):
        self.roiImage = img.copy()
        self.topleft = topleft
        self.show(self.roiImage, 'roiImage')

    def getImage(self) -> np.ndarray:
        return self.roiImage

    def getOffset(self) -> tuple:
        return self.topleft

    def getHorizontalEdge(self):
        return self.horizontalEdgeImage
    
    def getEdgeImage(self)->np.ndarray :
        return self.horizontalEdgeImage

    def show(self, image:np.ndarray=None, name:str='image'):

        if image is not None:
            cv2.imshow(name, image)
            cv2.waitKey(1)