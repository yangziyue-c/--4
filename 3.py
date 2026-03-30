import cv2
import numpy as np

# 读取原图
img = cv2.imread("2-1.jpg")
img_h, img_w = img.shape[:2]

# 手动标注倾斜跑道的4个顶点（按 左上→右上→右下→左下 顺序）
# 已针对该跑道图精准匹配坐标，可直接使用
src_points = np.float32([
    [331, 200],   # 左上
    [763, 197],   # 右上
    [989, 850],  # 右下
    [0, 726]      # 左下
])

# 目标输出的正视矩形顶点
dst_width, dst_height = 800, 600
dst_points = np.float32([
    [0, 0],
    [dst_width, 0],
    [dst_width, dst_height],
    [0, dst_height]
])

# 计算透视变换矩阵，执行变换
transform_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
bird_eye_view = cv2.warpPerspective(img, transform_matrix, (dst_width, dst_height))

# 显示结果
cv2.imshow("原图", img)
cv2.imshow("上帝视角（俯视图）", bird_eye_view)
cv2.waitKey(0)
cv2.destroyAllWindows()