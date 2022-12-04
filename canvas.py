import cv2
import numpy as np
import time
from typing import Tuple
import json

class Calib:
    def __init__(self):
        self.roiImage = None
        self.cls_img = None
        self.far_img = None
        self.topleft = None
        self.cls_top_left = None
        self.far_top_left = None
        self.horizontalEdgeImage = None
        self.cls_img_pts=None
        self.far_img_pts=None
        self.cls_wrd_pts=np.array([
        [-2401, 0,1263],[-2351, 0,1263],[-2301, 0,1263],[-2251,0,1263],[-2201, 0,1263],[-2151,0,1263],
        [-2401, 0,1213],[-2351, 0,1213],[-2301, 0,1213],[-2251,0,1213],[-2201, 0,1213],[-2151,0,1213],
        [-2401, 0,1163],[-2351, 0,1163],[-2301, 0,1163],[-2251,0,1163],[-2201, 0,1163],[-2151,0,1163],
        [-2401, 0,1113],[-2351, 0,1113],[-2301, 0,1113],[-2251,0,1113],[-2201, 0,1113],[-2151,0,1113],
        ], dtype=np.float32).reshape(-1, 3)
        self.far_wrd_pts=np.array([[-2401, 1000,1263],[-2351, 1000,1263],[-2301, 1000,1263],[-2251,1000,1263],[-2201, 1000,1263],[-2151,1000,1263],
        [-2401, 1000,1213],[-2351, 1000,1213],[-2301, 1000,1213],[-2251,1000,1213],[-2201, 1000,1213],[-2151,1000,1213],
        [-2401, 1000,1163],[-2351, 1000,1163],[-2301, 1000,1163],[-2251,1000,1163],[-2201, 1000,1163],[-2151,1000,1163],
        [-2401, 1000,1113],[-2351, 1000,1113],[-2301, 1000,1113],[-2251,1000,1113],[-2201, 1000,1113],[-2151,1000,1113]], dtype=np.float32).reshape(-1, 3)

    def setWorldPoints(self, tlx,tly,tlz, isClose):
        if isClose=='close':
            self.cls_wrd_pts=np.array([[tlx+50*x, tly, tlz-50*z] for z in range(4) for x in range(6)], dtype=np.float64)
            print('cls', self.cls_wrd_pts)
        else:
            self.far_wrd_pts = np.array([[tlx+50*x, tly, tlz-50*z] for z in range(4) for x in range(6)], dtype=np.float64)
            print('far', self.far_wrd_pts)

    def setImagePoints(self, pts, isClose):
        if isClose=='close':
            self.cls_img_pts = pts
        else:
             self.far_img_pts=pts
    
    def reset(self, isClose):
        if isClose=='close':
            self.cls_img_pts=None
            self.cls_wrd_pts=None
            self.cls_img =None
            self.cls_top_left=None
        else:
            self.far_img_pts=None
            self.far_wrd_pts=None
            self.far_img =None
            self.far_top_left=None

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

    def getBlurImage(self, image):
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 1)

    def rotateImage(self, img, angle) -> np.ndarray:
        h,w,c = img.shape
        cx,cy = w//2, h//2
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rotated_img = cv2.warpAffine(img, M, (w, h))
        return rotated_img

    def getHorizonCannyImage(self, img:np.ndarray, lower:int=50, upper:int=120):
        # if self.roiImage is not None:
            # h,w,c = self.roiImage.shape
            # cx,cy = w//2, h//2
            # M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            # rotated_img = cv2.warpAffine(self.roiImage, M, (w, h))
            # gray = cv2.cvtColor(rotated_img,cv2.COLOR_BGR2GRAY)
            # blur = cv2.GaussianBlur(gray, (5,5), 1)
        img = img.astype(np.uint8)

        canny = cv2.Canny(img, lower,upper)
        # dx = cv2.Sobel(img,cv2.CV_64FC1,1,0)
        # dy = cv2.Sobel(img,cv2.CV_64FC1,0,1)
        # gradient = np.rad2deg(np.arctan2(dx, dy))
        # print(gradient)
        # canny[np.abs(gradient)>50]=0
        self.show(canny, 'rotated')
        return canny

    def merge_close_point(self, corners:list, dst_threshold:float=3.):
        """
        corners: [(x,y), (x1,y1), ...]
        """
        
        points = corners.tolist() if isinstance(corners, np.ndarray) else corners
        new_point_set = []
        filtered_idx = []
        for i in range(len(points)):
            idxs=[]
            if i not in filtered_idx:
                for j in range(i+1, len(points)):
                    dst = np.sqrt((points[i][0]-points[j][0])**2+(points[i][1]-points[j][1])**2)
                    if dst<=dst_threshold:
                        idxs.append(j)
            if idxs:
                filtered_idx+=idxs
            else:
                new_point_set.append(points[i])

        return np.array(new_point_set).reshape(-1,2) if isinstance(corners, np.ndarray) else new_point_set

        
    def findcorner(self, row, col, lower:int, upper:int, vis:bool=True, ptn_type:str='cls'):
        gray = cv2.cvtColor(self.roiImage,cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 1)
        
        blur = np.float32(blur)
        h,w = blur.shape
        dst = cv2.cornerHarris(blur,3,3,0.04)
        kernel = np.ones((3, 3), np.uint8)
        dst = cv2.dilate(dst,kernel)
        ret, dst = cv2.threshold(dst,0.01*dst.max(),255,0)
        dst = np.uint8(dst)

        # find centroids
        ret, labels, stats, centroids = cv2.connectedComponentsWithStats(dst)
        refined_points = self.merge_close_point(centroids)

        # define the criteria to stop and refine the corners
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
        corners = cv2.cornerSubPix(blur,np.float32(refined_points),(5,5),(-1,-1),criteria)
        canny = self.getHorizonCannyImage(blur, lower, upper )
        corners = self.remove_out_lier(corners, canny)
        ######
        try:
            idx=None
            for th in [0.5, 1.0, 1.5, 2.0]:
                clustered = self.cluster_corners_v2(corners, row, col, thresh=th)
                idx = [i for idx in clustered for i in idx]
                if len(idx)==24:
                    break
            corners = corners[idx]

        except Exception as e:
            print(e)
            exit(0)
        if vis:
            img = self.roiImage.copy()
            for x,y in centroids.astype(np.int32):
                cv2.line(img, (max(x-3,0), y), (min(x+3,w-1),y), [0,0,255], 1)
                cv2.line(img, (x, max(y-3,0)),(x, min(y+3, h-1)), [0,0,255], 1)
            self.show(img, 'centroid')
            img = self.roiImage.copy()
            self.drawPoints(corners, self.roiImage.copy(), ptn_type)
        return corners+np.array(self.topleft)

    def drawPoints(self, pts, img, pattern):
        if pts is not None and img is not None:
            h,w,c = img.shape
            for i, pt in enumerate(pts.astype(np.int32)):
                x,y = pt
                cv2.putText(img, f'{i}', (x+3,y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 1)
                cv2.line(img, (max(x-3,0), y), (min(x+3,w-1),y), [0,255,0], 1)
                cv2.line(img, (x, max(y-3,0)),(x, min(y+3, h-1)), [0,255,0], 1)
            self.show(img, f'corner_{pattern}')


    def fitline(self, corners:np.ndarray)->np.array:
        n,c = corners.shape
        A = np.c_[corners[:,0],np.ones(n)]
        y = corners[:,1]
        u, d, vt = np.linalg.svd(A)
        len_d = len(d)
        if (d==0).sum():
            print(d)
        b = u.T@y
        x = vt.T@(b[:len_d]/d)
        return x

    def getInlierAndLoss(self, \
        line:np.array, 
        corners:np.ndarray,
        ninlier:int,
        threshold=1.,
        mask:np.array=None)-> Tuple[list, float]:
        n,c = corners.shape
        A = np.c_[corners[:,0],np.ones(n)]
        pred_y = A@line
        dist = np.sqrt((corners[:,1]-pred_y)**2)
        inlier_mask = dist<=threshold
        if mask is not None:
            inlier_mask&=mask
        inlier_idxs, loss = None, None
        if inlier_mask.sum()==ninlier:
            try:
                inlier_idxs = np.nonzero(inlier_mask)[0]
            except:
                print(inlier_idxs)
            loss = dist[inlier_mask].sum()
        return inlier_idxs, loss

    def cluster_corners_v2(self, corners, row:int, col:int, thresh:float=1.0):
        """
        """
        np.random.seed(int(time.time()))
        clusters = []

        orgidx = [i for i in range(corners.shape[0])]
        mask = np.ones(corners.shape[0], dtype=bool)
        try:
            for i in range(10):
                min_loss = 99999
                best_inliers=None
                best_line=None
                for j in range(100):
                    seed = np.random.choice(orgidx,2, replace=False)
                    try:
                        line = self.fitline(corners[seed])
                    except:
                        print(seed)
                    tmp_inliers, loss = self.getInlierAndLoss(line, corners, col, thresh, mask)
                    if (loss is not None):
                        if (min_loss >= loss):
                            min_loss = loss
                            best_inliers=tmp_inliers
                            best_line=line
                    
                if best_inliers is not None:
                    orgidx = list(set(orgidx)-set(best_inliers))
                    mask[best_inliers]=0
                    tmp = [[id, x] for id, x in zip(best_inliers, corners[best_inliers,0])]
                    tmp = sorted(tmp, key = lambda x: x[1])
                    best_inliers = [i[0] for i in tmp]
                    clusters.append([best_inliers,corners[best_inliers,1].mean(),best_line])

                if len(clusters) >=row:
                    break
        except:
            print('s')
                # img = self.roiImage.copy()
                # h,w,_ = img.shape
                # for x,y in corners[best_inliers].astype(np.int32):
                #     cv2.line(img, (max(x-3,0), y), (min(x+3,w-1),y), [0,255,0], 1)
                #     cv2.line(img, (x, max(y-3,0)),(x, min(y+3, h-1)), [0,255,0], 1)
                # self.show(img, f'corner{i}')

        # sort cluster by point y coordinate
        clusters=sorted(clusters, key=lambda x: x[1])
        return [idxs[0] for idxs in clusters]

    def clustering_corners(self, blur, canny, corners, size:tuple):
        tmp_pts=np.append(corners, np.ones(corners.shape[0]).reshape(-1,1), axis=-1)
        lines = self.find_lines(blur, canny)
        sorted_lines = []
        if len(lines)==size[1]:
            for line, sp, ep in lines:
                dist = line.dot(tmp_pts.transpose())
                dist = dist**2/(line[:2]**2).sum()
                mask = dist<=7.
                cluster = corners[mask]
                cluster = sorted(cluster, key=lambda x: x[0])
                if len(cluster) != size[0]:
                    raise Exception('Fail to find proper number of points that belong to pattern.')
                sorted_lines.append(cluster)
        else:
            raise Exception('fail clustering. Lines are not found.')
        return np.array(sorted_lines).reshape(-1,2)


    def remove_same_line(self, lines) -> np.array:
        filtered_line=[lines[0]]
        if 0:
            for candi in lines[1:]:
                exist=False
                for filtered in filtered_line:
                    dist = np.sqrt((candi[0]-filtered[0])**2+(candi[1]-filtered[1])**2)
                    dist+= np.sqrt((candi[2]-filtered[2])**2+(candi[3]-filtered[3])**2)
                    if dist<5:
                        exist=True
                        break
                if not exist:
                    filtered_line.append(candi)
        else:
            for candi in lines[1:]:
                exist=False
                cy = (candi[1]+candi[3])/2.
                for filtered in filtered_line:
                    fy = (filtered[1]+filtered[3])/2.
                    if np.sqrt((cy-fy)**2)<5:
                        exist=True
                        break
                if not exist:
                    filtered_line.append(candi)
        
        return np.array(filtered_line)

    def get_y_coordinates(self, param, x):
        y=None
        if param[1]!=0.:
            y=(-x*param[0]-param[2])/param[1]
        return y
    

    def filter_by_degree(self, lines):
        filtered_line=[]
        for line in lines:
            dx = abs(line[2]-line[0])
            dy = abs(line[3]-line[1])
            angle=abs(np.rad2deg(np.arctan2(dy,dx)))
            if angle>=55 and angle<=135:
                continue
            filtered_line.append(line)
        return np.array(filtered_line)

    def find_lines(self, blur, canny, vis=True):
        # dst = cv2.Sobel(blur, cv2.CV_32FC1, 0,1)
        # dst = np.absolute(dst)
        # dst = dst*(dst>50)
        # dst= np.clip(dst*canny,0,255).astype(np.uint8)
        dst = canny
        h,w = canny.shape

        rho = 1  # distance resolution in pixels of the Hough grid
        theta = np.pi / 90  # angular resolution in radians of the Hough grid
        threshold = int(w*0.2)  # minimum number of votes (intersections in Hough grid cell)
        min_line_length = int(w*0.3)  # minimum number of pixels making up a line
        max_line_gap = 30  # maximum gap in pixels between connectable line segments
        # creating a blank to draw lines on
        lines = cv2.HoughLinesP(dst, rho, theta, threshold, np.array([]),
                        min_line_length, max_line_gap)
        line_models = []
        if lines.shape[0]>0 :
            #fileter by degree
            lines = lines.squeeze()
            lines = self.filter_by_degree(lines)
            #sort by length
            lines = sorted(lines, key= lambda x: np.sqrt((x[0]-x[2])**2+(x[1]-x[3])**2))
            #sort by y offset
            lines = sorted(lines, key= lambda x: (x[1]+x[3])/2.)
            #filter by distance between line(remove same line)
            lines= self.remove_same_line(lines)
            #lines=lines[::-1][:4]
            #sort by y offset
            #lines = sorted(lines, key= lambda x: (x[1]+x[3])/2.)
            print('lines:', lines)

            for x1, y1, x2, y2 in lines:
                    param = np.cross([x1,y1,1], [x2,y2,1])
                    line_models.append((param, (x1, y1), (x2, y2)))


            if vis:
                line_image = canny.copy()
                line_image = cv2.cvtColor(line_image, cv2.COLOR_GRAY2BGR)
                for param, sp,ep in line_models:
                        py1 = self.get_y_coordinates(param, sp[0])
                        py2 = self.get_y_coordinates(param, ep[0])
                        cv2.line(line_image, (sp[0], int(py1)), (ep[0], int(py2)), (0, 0, 255), 1)
                cv2.imshow('dst', dst)
                cv2.imshow('line', line_image)
                cv2.waitKey(1)
        return line_models
    
    def remove_out_lier(self, corners, canny):
        h,w = canny.shape
        new_points = []
        for x,y in corners:
            ty = int(max(y-2, 0))
            by = int(min(y+3, h-1))
            tx = int(max(x-2, 0))
            bx = int(min(x+3, w-1))
            edges = canny[ty:by,tx:bx].sum()
            if edges >= 510:
                new_points.append([x,y])
        return np.array(new_points).reshape(-1,2)

    def show(self, image:np.ndarray=None, name:str='image'):

        if image is not None:
            cv2.imshow(name, image)
            cv2.waitKey(1)
            
    def compute_extrinsic(self, k, distCoef):
        if self.cls_img_pts is not None and \
            self.cls_wrd_pts is not None and \
            self.far_img_pts is not None and \
            self.far_wrd_pts is not None:
            img_points  = np.append(self.cls_img_pts, self.far_img_pts, axis=0)
            wrd_points = np.append(self.cls_wrd_pts, self.far_wrd_pts, axis=0)
            wrd_points = wrd_points.astype(img_points.dtype)
            #img_points  = np.array(cls_points, dtype=np.float32).reshape(-1,2)
            ret, self.rvec, self.tvec = cv2.solvePnP(wrd_points, img_points, k, distCoef, flags=cv2.SOLVEPNP_ITERATIVE)
            return ret
        return False

    def get_translation(self):
        self.Rw2c = np.linalg.inv(cv2.Rodrigues(self.rvec)[0])
        self.z,self.y,self.x = self.decompose_Rotmat2zyx(self.Rw2c)
        self.trans=-np.dot(self.Rw2c, self.tvec)
        print(f'x:{self.trans[0,0]:.2f}mm, y:{self.trans[1,0]:.2f}mm, z:{self.trans[2,0]:.2f}mm')

    def display(self, k, distCoef):
        
        if self.cls_img is not None:
            cls_img = self.cls_img.copy()
            h,w,_ = cls_img.shape
            repo_cls_img, jacobian = cv2.projectPoints(self.cls_wrd_pts, self.rvec, self.tvec, k, distCoef)
            repo_cls_img = repo_cls_img.squeeze()
            repo_cls_img -= self.cls_top_left
            for p in repo_cls_img:
                cv2.line(cls_img, (int(p[0])-2, int(p[1])), (int(p[0])+2, int(p[1])), (0,0,255), 1)
                cv2.line(cls_img, (int(p[0]), int(p[1])-2), (int(p[0]), int(p[1])+2), (0,0,255), 1)
            cv2.imshow('cls', cls_img)

        if self.far_img is not None:
            far_img = self.far_img.copy()
            h,w,_ = far_img.shape
            repo_far_img, jacobian = cv2.projectPoints(self.far_wrd_pts, self.rvec, self.tvec, k, distCoef)
            repo_far_img=repo_far_img.squeeze()
            repo_far_img-=self.far_top_left
            for p in repo_far_img:
                cv2.line(far_img, (int(p[0])-2, int(p[1])), (int(p[0])+2, int(p[1])), (0,0,255), 1)
                cv2.line(far_img, (int(p[0]), int(p[1])-2), (int(p[0]), int(p[1])+2), (0,0,255), 1)
            cv2.imshow('far', far_img)

        if cls_img is not None or far_img is not None:
            cv2.waitKey(1)

    def output_result(self, intrinsic, fname):
        
        output = {'rvec': self.rvec.tolist(),
        'tvec': self.tvec.tolist(),
        'lateral': self.trans[0,0],
        'longitudinal': self.trans[1,0],
        'height': self.trans[2,0],
        'z':self.z,
        'y':self.y,
        'x':self.x}
        output.update(intrinsic)
        with open(fname,'w') as f:
            json.dump(output, f)

    def decompose_Rotmat2zyx(self, rot):
        sy = np.sqrt(rot[0,0] * rot[0,0] +  rot[1,0] * rot[1,0])
        singular = sy < 1e-6
        if not singular:
            x = np.rad2deg(np.arctan2(rot[2,1] , rot[2,2]))
            y = np.rad2deg(np.arctan2(-rot[2,0], sy))
            z = np.rad2deg(np.arctan2(rot[1,0], rot[0,0]))
        else:
            x = np.rad2deg(np.arctan2(-rot[1,2] , rot[1,1]))
            y = np.rad2deg(np.arctan2(-rot[2,0], sy))
            z = 0

        if 0:    
            z = np.rad2deg(np.arctan2(rot[1,0],rot[0,0]))
            y = np.rad2deg(np.arcsin(rot[2,0]))
            x = np.rad2deg(np.arctan2(rot[2,1],rot[2,2]))
        print(f'z:{z:.3f}, y:{y:.3f}, x:{x:.3f}')
        return z,y,x