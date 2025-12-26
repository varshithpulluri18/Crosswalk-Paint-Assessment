import cv2, numpy as np
def warp_topdown(bgr, pts, size=(800,500)):
    src = np.array(pts, np.float32)
    dst = np.array([[0,0],[size[0]-1,0],[size[0]-1,size[1]-1],[0,size[1]-1]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    rect = cv2.warpPerspective(bgr, H, size)
    return rect, H
