import cv2, numpy as np
def stripe_mask_L(rect_bgr, adaptive=False):
    L = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB)[:,:,0]
    if adaptive:
        m = cv2.adaptiveThreshold(L,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,-5)
    else:
        _, m = cv2.threshold(L,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT,(5,3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,k, 1)
    num, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1,num):
        x,y,w,h,a = st[i]
        if a < 0.005 * m.size: continue
        aspect = max(w,h)/max(1,min(w,h))
        if aspect > 3.0: keep[lab==i]=255
    return keep
