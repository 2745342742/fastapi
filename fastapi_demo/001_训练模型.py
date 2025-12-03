from ultralytics import YOLO
def train_model():
            
        # 加载预训练模型
        model = YOLO('yolov8n.pt')

        # 训练模型
        results = model.train(
            data='data.yaml',  # 数据集配置文件
            epochs=300,  # 训练轮次
            imgsz=640,  # 输入图片尺寸
            batch=16,  # 减小批量大小
            device='0',  # 使用GPU 0 (如果是CPU则设为'cpu')
            workers=0,  # Windows必须设为0
            name='my_train',  # 为训练任务命名
            
            # 关键优化参数
            optimizer='auto',  # 自动选择最佳优化器
            lr0=0.01,  # 初始学习率
            lrf=0.01,  # 最终学习率
            momentum=0.937,  # SGD动量
            
            # 数据增强
            hsv_h=0.015,  # 图像HSV-Hue增强
            hsv_s=0.7,  # 图像HSV-Saturation增强
            hsv_v=0.4,  # 图像HSV-Value增强
            fliplr=0.5,  # 图像左右翻转
            mosaic=1.0,  # 马赛克数据增强
            
            # 训练策略
            warmup_epochs=5,  # 预热轮次
            box=7.5,  # 框损失权重
            cls=0.5,  # 分类损失权重
            
            # 验证和保存
            val=True,  # 训练时进行验证
            save=True,  # 保存最佳模型
            plots=True,  # 绘制训练图表
        )
        print('模型训练完成！')


if __name__ == '__main__':
    train_model()