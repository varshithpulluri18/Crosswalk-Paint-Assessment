import cv2, json, os, sys
imgp = sys.argv[1]
pts, img = [], cv2.imread(imgp).copy()
def cb(event,x,y,flags,param):
    if event==cv2.EVENT_LBUTTONDOWN and len(pts)<4:
        pts.append([int(x),int(y)])
        cv2.circle(img,(x,y),5,(0,255,0),-1)
        cv2.imshow('click 4 corners (order clockwise)', img)
cv2.imshow('click 4 corners (order clockwise)', img)
cv2.setMouseCallback('click 4 corners (order clockwise)', cb)
while True:
    if cv2.waitKey(1)==13 and len(pts)==4: break  # Enter to save
json.dump(pts, open(os.path.join('annots','quads',os.path.basename(imgp)+'.json'),'w'))
