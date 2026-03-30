import cv2
import numpy as np

# 创建窗口
cv2.namedWindow("Control", cv2.WINDOW_NORMAL)
cv2.namedWindow("Mask 掩膜", cv2.WINDOW_NORMAL)
cv2.namedWindow("Result 抠图结果", cv2.WINDOW_NORMAL)

# 读取图片
img = cv2.imread("5-1.png")
# 空回调函数，滑动条必需
def nothing(x):
    pass

# 创建6个滑动条，对应HSV的上下限
cv2.createTrackbar("H_min", "Control", 88, 179, nothing)
cv2.createTrackbar("H_max", "Control", 130, 179, nothing)
cv2.createTrackbar("S_min", "Control", 118, 255, nothing)
cv2.createTrackbar("S_max", "Control", 255, 255, nothing)
cv2.createTrackbar("V_min", "Control", 76, 255, nothing)
cv2.createTrackbar("V_max", "Control", 255, 255, nothing)

while True:
    # 实时读取滑动条数值
    h_min = cv2.getTrackbarPos("H_min", "Control")
    h_max = cv2.getTrackbarPos("H_max", "Control")
    s_min = cv2.getTrackbarPos("S_min", "Control")
    s_max = cv2.getTrackbarPos("S_max", "Control")
    v_min = cv2.getTrackbarPos("V_min", "Control")
    v_max = cv2.getTrackbarPos("V_max", "Control")

    # 转HSV色彩空间，生成掩膜
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_hsv = np.array([h_min, s_min, v_min])
    upper_hsv = np.array([h_max, s_max, v_max])
    mask = cv2.inRange(hsv_img, lower_hsv, upper_hsv)

    # 按位与，实现目标物体抠图
    result = cv2.bitwise_and(img, img, mask=mask)

    # 实时显示结果
    cv2.imshow("Mask 掩膜", mask)
    cv2.imshow("Result 抠图结果", result)

    # 按Q键退出程序
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()