import cv2
import numpy as np

# 打开默认摄像头，也可替换为视频文件路径：cv2.VideoCapture("test_video.mp4")
cap = cv2.VideoCapture(0)
# 设置ROI区域大小（居中）
roi_width, roi_height = 400, 300

while True:
    ret, frame = cap.read()
    if not ret:
        print("摄像头读取失败，程序退出")
        break
    
    # 计算ROI居中坐标
    frame_h, frame_w = frame.shape[:2]
    x1 = (frame_w - roi_width) // 2
    y1 = (frame_h - roi_height) // 2
    x2, y2 = x1 + roi_width, y1 + roi_height

    # 截取ROI并做灰度化+Canny边缘检测
    roi_region = frame[y1:y2, x1:x2]
    roi_gray = cv2.cvtColor(roi_region, cv2.COLOR_BGR2GRAY)
    roi_canny = cv2.Canny(roi_gray, threshold1=50, threshold2=150)
    # 单通道边缘图转回3通道，用于叠加回原彩图
    roi_result = cv2.cvtColor(roi_canny, cv2.COLOR_GRAY2BGR)

    # 叠加处理后的ROI到原图，绘制绿色边框
    frame[y1:y2, x1:x2] = roi_result
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), thickness=2)

    # 显示画面，按Q键退出
    cv2.imshow("ROI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()