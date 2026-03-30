import cv2
import numpy as np

# 读取图片
img1 = cv2.imread("2-1.jpg")
img2 = cv2.imread("4-1.png")
img_line_result1 = img1.copy()
img_circle_result = img2.copy()

# 预处理：灰度化+边缘检测
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
canny1 = cv2.Canny(gray1, 90, 120)

gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
canny2 = cv2.Canny(gray2, 50, 150)

# ---------------------- 直线检测 ----------------------
lines = cv2.HoughLinesP(
    canny1,
    rho=2,                  # 距离分辨率
    theta=np.pi/360,        # 角度分辨率
    threshold=80,           # 累加阈值，数值越高检测越严格
    minLineLength=45,       # 最小直线长度
    maxLineGap=25           # 最大线段间隙
)

# 绘制红色直线
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(img_line_result1, (x1, y1), (x2, y2), (0, 0, 255), 2)

# ---------------------- 圆检测 ----------------------
# 预处理：中值模糊降噪，提升圆检测精度
blur_gray = cv2.medianBlur(gray2, 9)
circles = cv2.HoughCircles(
    blur_gray,
    method=cv2.HOUGH_GRADIENT,
    dp=1,                   # 累加器分辨率与图像分辨率的比值
    minDist=100,            # 检测到的圆的圆心之间的最小距离
    param1=50,              # Canny边缘检测的高阈值
    param2=40,              # 累加器阈值，数值越高检测越严格
    minRadius=20,           # 最小圆半径
    maxRadius=500           # 最大圆半径
)

# 绘制圆周（黄色）和圆心（绿色）
if circles is not None:
    circles = np.uint16(np.around(circles))
    for circle in circles[0, :]:
        cv2.circle(img_circle_result, (circle[0], circle[1]), circle[2], (0, 255, 255), 2)
        cv2.circle(img_circle_result, (circle[0], circle[1]), 3, (0, 255, 0), -1)

# 显示结果
#cv2.imshow("直线检测结果", img_line_result1)
#cv2.imshow("边缘检测结果", canny1)

cv2.imshow("圆检测结果", img_circle_result)
cv2.imshow("中值模糊检测结果", blur_gray)
cv2.waitKey(0)
cv2.destroyAllWindows()