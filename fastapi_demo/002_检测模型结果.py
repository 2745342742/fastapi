#检测模型结果

from ultralytics import YOLO
#模型训练完后自动保存到：pythonfastapi\fastapi_demo\runs\detect\train6\weights\best.pt
#bset.pt 存放最优训练模型（适用最终应用）
#last.pt 存放最后一轮训练模型（适用继续训练）

#加载已训练后模型
a1 =YOLO(r'D:\pycharm\pythonfastapi\fastapi_demo\runs\detect\my_train3\weights\best.pt')
#目标检测
#a1('a001_video.mp4',show =True,save =True)
#a1('002_smoke.jpg',show =True,save =True)