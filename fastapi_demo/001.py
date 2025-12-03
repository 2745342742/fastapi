# import uvicorn
# from fastapi import FastAPI
# from fastapi.responses import StreamingResponse
# import cv2
# from contextlib import asynccontextmanager
#
# app = FastAPI()
#
# # 打开摄像头
# camera = cv2.VideoCapture(0)
#
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     yield
#     camera.release()  # 释放摄像头资源
#
# app.add_event_handler("startup", lambda: None)  # 启动时的处理
# app.add_event_handler("shutdown", lambda: None)  # 关闭时的处理
# app.lifespan = lifespan
#
#
# def generate_frames():
#     while True:
#         success, frame = camera.read()  # 读取摄像头图像
#         if not success:
#             print("打开失败")
#             break
#         else:
#             #frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  #灰度处理
#             # 将图像编码为 JPEG 格式
#             ret, buffer = cv2.imencode('.jpg', frame)  # 使用彩色图像
#             frame = buffer.tobytes()  # 转换为字节流
#             yield (b'--frame\r\n'
#                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')  # 生成图像流
#
# @app.get('/video_feed')
# async def video_feed():
#     return StreamingResponse(generate_frames(), media_type='multipart/x-mixed-replace; boundary=frame')
#
# if __name__ == '__main__':
#     uvicorn.run("001:app", port=8081, reload=True)
import torch
print(torch.__version__)          # PyTorch 版本
print(torch.cuda.is_available())
print(torch.backends.cudnn.enabled)  # 应为 True# 是否支持 CUDA

print(torch.cuda.current_device())  # 应返回 0（默认 GPU 索引）
# import sys
# print(sys.executable)  # 打印当前解释器路径
# import torch
# print(torch.__version__)  # 检查 PyTorch 是否可用