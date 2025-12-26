import cv2, numpy as np
def coverage(mask): return 100.0*(mask>0).sum()/mask.size
def contrast_L(rect_bgr, mask):
    L = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB)[:,:,0]
    s, b = L[mask>0], L[mask==0]
    if len(s)==0 or len(b)==0: return 0.0
    sm, bm = np.median(s), np.median(b)
    return float((sm-bm)/(sm+bm+1e-6))
def continuity(mask):  # gap fraction along vertical axis in rectified view
    gaps=[]
    cols = np.where(mask.sum(0)>0)[0]
    for c in cols:
        col = mask[:,c]>0
        if not col.any(): continue
        best=cur=0; inside=False
        for v in col:
            if v: inside=True; best=max(best,cur); cur=0
            else: 
                if inside: cur+=1
        best=max(best,cur)
        gaps.append(best/len(col))
    return float(np.median(gaps) if gaps else 1.0)
def decide(cov, cm, cont, cov_thr=40, cm_thr=0.25, cont_thr=0.20):
    return (cov<cov_thr) or (cm<cm_thr) or (cont>cont_thr)
