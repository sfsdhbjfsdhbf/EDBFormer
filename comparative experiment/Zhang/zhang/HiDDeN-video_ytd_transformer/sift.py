import numpy as np
import cv2

def sift_kp(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(image, None)
    kp_image = cv2.drawKeypoints(gray_image, kp, None)
    return kp_image, kp, des


def get_good_match(des1, des2):
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


def siftImageAlignment(img1, img2):
    _, kp1, des1 = sift_kp(img1)
    _, kp2, des2 = sift_kp(img2)
    goodMatch = get_good_match(des1, des2)
    if len(goodMatch) > 4:
        ptsA = np.float32([kp1[m.queryIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ptsB = np.float32([kp2[m.trainIdx].pt for m in goodMatch]).reshape(-1, 1, 2)
        ransacReprojThreshold = 4
        H, status = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, ransacReprojThreshold)
        imgOut = cv2.warpPerspective(img2, H, (img1.shape[1], img1.shape[0]),
                                     flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    return imgOut, H, status


def pad_black(img1, img2): # 填充黑色在右下方
    img_r = img1.shape[0] - img2.shape[0]  # 第0个维度填充到img1的像素点个数
    img_b = img1.shape[1] - img2.shape[1]  # 第1个维度填充到img1的像素点个数
    img2 = np.pad(img2, ((0, img_r), (0, img_b), (0, 0)), 'constant', constant_values=0)
    return img2





if __name__ == '__main__':
    img1 = cv2.imread('./encoded.png')
    img2 = cv2.imread('./small.jpg')
    print(img1.shape)
    # img2 = pad_black(img1, img2)# 填充黑色在右下方
    # cv2.imwrite('./img/222222.jpg', img2)
    print(img2.shape)
    result, _, _ = siftImageAlignment(img1, img2)

    # 缩放
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(result, None)
    print(kp[0].pt)
    print(kp[1].pt)
    print(kp[2].pt)

    print(des)
    cv2.imwrite('./sift.jpg', result)