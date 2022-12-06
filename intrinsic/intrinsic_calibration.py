import numpy as np
import cv2 as cv
import json


def intrinsic_calibration(images, outfile, pattern_size:tuple=(8,5)):
    r,c = pattern_size
    # termination criteria
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((r*c,3), np.float32)
    objp[:,:2] = np.mgrid[0:r,0:c].T.reshape(-1,2)
    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
    for fname in images:
        img = cv.imread(fname)
        h,w,_ = img.shape
        # test=cv.resize(img, (w//2,h//2))
        # cv.imshow('img', test)
        # cv.waitKey(0)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, (r,c), None)
        # If found, add object points, image points (after refining them)
        if ret == True:
            objpoints.append(objp)
            corners2 = cv.cornerSubPix(gray,corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners)
            # Draw and display the corners
            cv.drawChessboardCorners(img, (r,c), corners2, ret)
            test=cv.resize(img, (w//2,h//2))
            # cv.imshow('img', test)
            # cv.waitKey(0)
    cv.destroyAllWindows()
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    calib = {"k":mtx.tolist(), 'distCoeff':dist.tolist(), 'img_width':gray.shape[1], 'img_height':gray.shape[0]}
    with open(outfile,'w') as f:
        json.dump(calib, f)
    retification(img,mtx, dist)
    return ret

def retification(img, m,dist):
    
    h,w,_ = img.shape
    mapx, mapy = cv.initUndistortRectifyMap(m, dist, None, None, (w,h),5)
    dst = cv.remap(img, mapx, mapy, cv.INTER_LINEAR)
    half = cv.resize(img, (w//2, h//2))
    dst = cv.resize(dst, (w//2, h//2))
    cv.imshow('half', half)
    cv.imshow('remap', dst)
    cv.waitKey(0)