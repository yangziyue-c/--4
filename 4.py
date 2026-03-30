import cv2
import numpy as np
import os

# ---------------------- 1. 读取图片 ----------------------
img = cv2.imread("4-1.png")

result_img = img.copy()
img_h, img_w = img.shape[:2]

# ---------------------- 2. 图像预处理 ----------------------
# 转灰度图
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# 二值化（根据图片实际亮度调整阈值，这里用200是针对白底图）
_, binary = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)

# ---------------------- 3. 提取所有轮廓 ----------------------
# RETR_EXTERNAL：只提取最外层轮廓，忽略内部嵌套的
# CHAIN_APPROX_SIMPLE：压缩轮廓点，节省内存
contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if len(contours) == 0:
    print("【提示】未检测到任何轮廓，请检查二值化阈值是否合适。")
    exit()

print(f"【成功】共检测到 {len(contours)} 个轮廓。")

# ---------------------- 4. 绘制所有轮廓（新增要求） ----------------------
# 颜色：浅灰色 (180, 180, 180)，线宽：2
# 这样所有轮廓都能看到，但不会抢了后续筛选结果的风头
cv2.drawContours(result_img, contours, -1, (180, 180, 180), 2)

# ---------------------- 5. 筛选1：面积最大的形状 ----------------------
max_area = 0
max_area_cnt = None
max_area_idx = -1

for i, cnt in enumerate(contours):
    area = cv2.contourArea(cnt)
    if area > max_area:
        max_area = area
        max_area_cnt = cnt
        max_area_idx = i

# 绘制最大面积轮廓（绿色，线宽3）
if max_area_cnt is not None:
    cv2.drawContours(result_img, [max_area_cnt], -1, (0, 255, 0), 3)
    # 标注文字
    cv2.putText(result_img, f"Largest Area: {int(max_area)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    print(f"最大形状面积：{int(max_area)} 像素")

# ---------------------- 6. 筛选2：最不规则的形状 ----------------------
# 判定规则：(周长^2) / 面积。数值越大，形状越不规则（圆形的这个值最小，约4π）
max_irregular_ratio = 0
irregular_cnt = None

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 100:  # 过滤掉面积太小的噪点
        continue
    perimeter = cv2.arcLength(cnt, True)  # True表示闭合轮廓
    # 计算不规则度
    ratio = (perimeter ** 2) / area
    
    if ratio > max_irregular_ratio:
        max_irregular_ratio = ratio
        irregular_cnt = cnt

# 绘制最不规则轮廓（红色，线宽3）
if irregular_cnt is not None:
    cv2.drawContours(result_img, [irregular_cnt], -1, (0, 0, 255), 3)
    cv2.putText(result_img, "Most Irregular", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    print(f"最不规则形状的不规则度指数：{max_irregular_ratio:.2f}")

# ---------------------- 7. 显示结果 ----------------------
# 把二值图也显示出来，方便调试
cv2.imshow("Step1: 二值化图", binary)
cv2.imshow("Step2: 轮廓筛选结果", result_img)

print("\n【提示】按任意键关闭所有窗口...")
cv2.waitKey(0)
cv2.destroyAllWindows()