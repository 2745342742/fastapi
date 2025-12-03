from fastapi import APIRouter, UploadFile, File, HTTPException, Form, WebSocket
from ultralytics import YOLO
import cv2
import numpy as np
import os
import logging
from pathlib import Path
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, HTMLResponse
import asyncio
import io
import base64
from datetime import datetime
import json
import uuid
from pydantic import BaseModel
from typing import List, Optional, Tuple

# 创建路由
router = APIRouter(
    tags=["目标检测"],
    responses={404: {"description": "Not found"}},
)

logger = logging.getLogger(__name__)

# 获取当前文件所在目录的绝对路径
current_dir = Path(__file__).parent.parent
# 修改为使用训练好的best.pt模型
model_path = Path("D:/pycharm/pythonfastapi/fastapi_demo/runs/detect/my_train3/weights/best.pt")

# 确保模型文件存在
if not model_path.exists():
    logger.error(f"模型文件不存在: {model_path}")
    raise FileNotFoundError(f"模型文件不存在: {model_path}")

# 全局变量用于控制处理状态
processing_status = {
    "is_processing": False,
    "current_frame": None,
    "output_path": None,
    "camera_active": False
}

# 创建保存结果的目录
results_dir = current_dir / 'results'
results_dir.mkdir(exist_ok=True)

# 创建保存视频的目录
videos_dir = current_dir / 'processed_videos'
videos_dir.mkdir(exist_ok=True)

# 加载模型
try:
    model = YOLO(str(model_path))
    logger.info(f"已加载模型: {model_path}")
except Exception as e:
    logger.error(f"加载模型失败: {str(e)}")
    raise

# 全局变量用于存储摄像头对象
camera = None

class CameraConfig(BaseModel):
    """摄像头配置模型"""
    rtsp_url: Optional[str] = None
    camera_id: Optional[int] = None
    username: Optional[str] = None
    password: Optional[str] = None
    resolution: Optional[Tuple[int, int]] = (1280, 720)
    fps: Optional[int] = 30

async def initialize_camera(config: CameraConfig):
    """初始化摄像头，支持RTSP和本地摄像头"""
    global camera
    
    try:
        if camera is not None:
            camera.release()
            camera = None
            
        # 根据配置选择摄像头类型
        if config.rtsp_url:
            # RTSP摄像头
            if config.username and config.password:
                # 如果提供了用户名和密码，构建认证URL
                rtsp_url = config.rtsp_url.replace('rtsp://', f'rtsp://{config.username}:{config.password}@')
            else:
                rtsp_url = config.rtsp_url
                
            logger.info(f"正在连接RTSP摄像头: {rtsp_url}")
            camera = cv2.VideoCapture(rtsp_url)
            
            # 设置RTSP流的缓冲区大小
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        else:
            # 本地摄像头
            camera_id = config.camera_id if config.camera_id is not None else 0
            logger.info(f"正在连接本地摄像头 (ID: {camera_id})")
            camera = cv2.VideoCapture(camera_id)
            
        if not camera.isOpened():
            raise Exception(f"无法打开摄像头 (URL: {config.rtsp_url if config.rtsp_url else f'ID: {config.camera_id}'})")
            
        # 设置摄像头参数
        width, height = config.resolution
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, config.fps)
        
        logger.info("摄像头初始化成功")
        return True
        
    except Exception as e:
        logger.error(f"摄像头初始化失败: {str(e)}")
        return False

@router.post("/camera/connect")
async def connect_camera(config: CameraConfig):
    """连接摄像头"""
    try:
        success = await initialize_camera(config)
        if not success:
            raise HTTPException(status_code=500, detail="摄像头连接失败")
        return {"message": "摄像头连接成功"}
    except Exception as e:
        logger.error(f"连接摄像头时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/camera/disconnect")
async def disconnect_camera():
    """断开摄像头连接"""
    global camera
    try:
        if camera is not None:
            camera.release()
            camera = None
        return {"message": "摄像头已断开连接"}
    except Exception as e:
        logger.error(f"断开摄像头连接时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/status")
async def get_camera_status():
    """获取摄像头状态"""
    global camera
    try:
        if camera is None:
            return {"status": "disconnected"}
            
        is_opened = camera.isOpened()
        if not is_opened:
            return {"status": "disconnected"}
            
        # 尝试读取一帧来验证摄像头是否正常工作
        ret, _ = camera.read()
        if not ret:
            return {"status": "error", "message": "无法读取摄像头画面"}
            
        return {
            "status": "connected",
            "resolution": (
                int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ),
            "fps": int(camera.get(cv2.CAP_PROP_FPS))
        }
    except Exception as e:
        logger.error(f"获取摄像头状态时出错: {str(e)}")
        return {"status": "error", "message": str(e)}

async def generate_frames():
    """从摄像头捕获视频帧并进行YOLO检测"""
    global camera
    
    try:
        if camera is None:
            raise Exception("摄像头未初始化")

        while True:
            # 检查摄像头状态
            if not camera.isOpened():
                logger.warning("摄像头已断开连接")
                break

            # 读取一帧
            success, frame = camera.read()
            if not success:
                logger.warning("读取摄像头画面失败")
                continue

            # 使用YOLO进行检测
            results = model(frame)
            
            # 获取检测结果
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = box.cls[0].item()
                    class_name = model.names[int(cls)]
                    
                    detections.append({
                        "class_name": class_name,
                        "confidence": conf,
                        "bbox": [x1, y1, x2, y2]
                    })
                    
                    # 在帧上绘制检测框
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"{class_name} {conf:.2f}", (int(x1), int(y1)-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # 将帧转换为JPEG格式
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue

            # 构建响应头
            headers = {
                "Content-Type": "image/jpeg",
                "Content-Length": str(len(buffer)),
                "X-Detections": json.dumps({"detections": detections})
            }

            # 发送帧数据
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(buffer)).encode() + b'\r\n'
                   b'X-Detections: ' + json.dumps({"detections": detections}).encode() + b'\r\n\r\n' + 
                   buffer.tobytes() + b'\r\n')

            # 控制帧率
            await asyncio.sleep(0.03)  # 约30fps

    except Exception as e:
        logger.error(f"生成帧时出错: {str(e)}")
        raise
    finally:
        if camera is not None:
            camera.release()
            camera = None

# 定义响应模型
class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]

class VideoDetectionResponse(BaseModel):
    detections: List[DetectionResult]
    frame_count: int
    total_frames: int

class VideoInfo(BaseModel):
    filename: str
    path: str
    size: int
    created_at: str

class VideoListResponse(BaseModel):
    videos: List[VideoInfo]

@router.post("/detect/image", response_model=List[DetectionResult])
async def detect_image(file: UploadFile = File(...)):
    """处理图片检测请求"""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 使用绝对路径加载模型
        model = YOLO(str(model_path))
        # 设置置信度阈值为0.25
        results = model(image, conf=0.25)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                class_name = model.names[cls]
                
                detections.append({
                    "class_name": class_name,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2]
                })
        
        # 使用plot方法绘制检测框
        processed_image = results[0].plot()
        
        # 将处理后的图片转换为base64格式
        _, buffer = cv2.imencode('.jpg', processed_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # 返回包含检测结果和处理后图片的JSON响应
        return JSONResponse({
            "detections": detections,
            "image": img_base64
        })
    except Exception as e:
        logger.error(f"图片处理出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    """处理视频检测请求"""
    try:
        if not file:
            raise HTTPException(status_code=400, detail="No file uploaded")
        
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
            raise HTTPException(status_code=400, detail="Unsupported video format. Please upload MP4, AVI, or MOV files.")

        # 创建临时文件
        temp_dir = "temp"
        os.makedirs(temp_dir, exist_ok=True)
        temp_filename = f"{temp_dir}/{uuid.uuid4()}_{file.filename}"
        
        # 保存上传的文件
        with open(temp_filename, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"Video file saved to: {temp_filename}")

        # 使用OpenCV读取视频
        cap = cv2.VideoCapture(temp_filename)
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail="Failed to open video file")

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"Video info - FPS: {fps}, Total frames: {total_frames}, Resolution: {width}x{height}")

        async def process_video():
            """处理视频并返回流式响应"""
            try:
                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # 使用YOLO进行检测
                    results = model(frame)
                    
                    # 获取检测结果
                    detections = []
                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = box.conf[0].item()
                            cls = int(box.cls[0].item())
                            class_name = model.names[cls]
                            
                            detections.append({
                                "class_name": class_name,
                                "confidence": conf,
                                "bbox": [x1, y1, x2, y2]
                            })

                    # 在帧上绘制检测结果
                    processed_frame = results[0].plot()
                    
                    # 将帧转换为JPEG格式
                    _, buffer = cv2.imencode('.jpg', processed_frame)
                    frame_bytes = buffer.tobytes()

                    # 构建响应头
                    headers = {
                        "Content-Type": "image/jpeg",
                        "Content-Length": str(len(frame_bytes)),
                        "X-Detections": json.dumps({"detections": detections}),
                        "X-Frame-Count": str(frame_count),
                        "X-Total-Frames": str(total_frames)
                    }

                    # 发送帧数据
                    yield b"--frame\r\n"
                    yield f"Content-Type: image/jpeg\r\nContent-Length: {len(frame_bytes)}\r\n".encode()
                    yield f"X-Detections: {json.dumps({'detections': detections})}\r\n".encode()
                    yield f"X-Frame-Count: {frame_count}\r\n".encode()
                    yield f"X-Total-Frames: {total_frames}\r\n\r\n".encode()
                    yield frame_bytes
                    yield b"\r\n"

                    frame_count += 1
                    # 控制帧率
                    await asyncio.sleep(0.03)  # 约30fps

            except Exception as e:
                logger.error(f"处理视频时出错: {str(e)}")
                raise
            finally:
                cap.release()
                try:
                    os.remove(temp_filename)
                    logger.info(f"临时文件已删除: {temp_filename}")
                except Exception as e:
                    logger.error(f"删除临时文件时出错: {str(e)}")

        return StreamingResponse(
            process_video(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )

    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/process_existing/{filename}")
async def process_existing_video(filename: str):
    """处理已存在的视频文件"""
    try:
        # 检查文件是否存在
        video_path = current_dir / 'runs' / 'detect' / 'predict7' / filename
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="视频文件不存在")
        
        # 检查文件类型
        if not filename.lower().endswith(('.mp4', '.avi', '.mov')):
            raise HTTPException(status_code=400, detail="不支持的文件格式")
        
        logger.info(f"开始处理现有视频: {video_path}")
        
        # 设置处理状态
        processing_status["is_processing"] = True
        
        # 返回流式响应
        return StreamingResponse(
            generate_frames(),
            media_type='multipart/x-mixed-replace; boundary=frame'
        )
        
    except Exception as e:
        logger.error(f"处理视频时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/processing_status")
async def get_processing_status():
    """获取处理状态"""
    return {"is_processing": processing_status["is_processing"]}

@router.get("/processed_videos", response_model=VideoListResponse)
async def list_processed_videos():
    try:
        videos = []
        for file in videos_dir.glob('*.mp4'):
            videos.append({
                "filename": file.name,
                "path": str(file),
                "size": file.stat().st_size,
                "created_at": datetime.fromtimestamp(file.stat().st_ctime).strftime("%Y-%m-%d %H:%M:%S")
            })
        return {"videos": sorted(videos, key=lambda x: x["created_at"], reverse=True)}
    except Exception as e:
        logger.error(f"获取视频列表时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/download/{filename}")
async def download_video(filename: str):
    try:
        video_path = videos_dir / filename
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="视频文件不存在")
        
        return FileResponse(
            path=video_path,
            filename=filename,
            media_type="video/mp4"
        )
    except Exception as e:
        logger.error(f"下载视频时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/list_videos")
async def list_videos():
    """获取可处理的视频列表"""
    try:
        video_dir = current_dir / 'runs' / 'detect' / 'predict7'
        if not video_dir.exists():
            return {"videos": []}
        
        # 获取所有视频文件
        videos = [f.name for f in video_dir.glob('*.avi')]
        return {"videos": videos}
    except Exception as e:
        logger.error(f"获取视频列表时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.websocket("/ws/camera")
async def websocket_camera(websocket: WebSocket):
    """处理摄像头视频流"""
    await websocket.accept()
    processing_status["camera_active"] = True
    
    try:
        # 打开摄像头
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise HTTPException(status_code=500, detail="无法打开摄像头")
        
        while processing_status["camera_active"]:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 使用YOLO模型进行检测
            results = model(frame)
            processed_frame = results[0].plot()
            
            # 获取检测结果
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    detections.append({
                        "class_name": model.names[cls],
                        "confidence": conf,
                        "bbox": [round(x1), round(y1), round(x2), round(y2)]
                    })

            # 在帧上绘制检测结果
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{det['class_name']} {det['confidence']:.2f}"
                cv2.putText(processed_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 将帧转换为JPEG格式
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            if not ret:
                continue

            # 构建响应头
            headers = {
                'Content-Type': 'image/jpeg',
                'Content-Length': str(len(buffer)),
                'Result': json.dumps({
                    "detections": detections,
                    # "frame_count": frame_count,
                    # "total_frames": total_frames
                })
            }

            # 发送帧数据
            await websocket.send_bytes(buffer.tobytes())
            
            # 控制帧率
            await asyncio.sleep(0.03)  # 约30fps
            
    except Exception as e:
        logger.error(f"摄像头处理出错: {str(e)}")
    finally:
        processing_status["camera_active"] = False
        cap.release()
        await websocket.close()

@router.post("/save_frame")
async def save_frame(frame_data: str = Form(...)):
    """保存当前帧为图片"""
    try:
        # 解码base64图片数据
        image_data = base64.b64decode(frame_data.split(',')[1])
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_{timestamp}.jpg"
        save_path = results_dir / filename
        
        # 保存图片
        cv2.imwrite(str(save_path), frame)
        
        return {"message": "图片保存成功", "filename": filename}
    except Exception as e:
        logger.error(f"保存图片时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/save_video")
async def save_video(video_data: str = Form(...)):
    """保存视频检测结果"""
    try:
        # 解码base64视频数据
        video_data = base64.b64decode(video_data.split(',')[1])
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_{timestamp}.mp4"
        save_path = results_dir / filename
        
        # 保存视频
        with open(save_path, 'wb') as f:
            f.write(video_data)
        
        return {"message": "视频保存成功", "filename": filename}
    except Exception as e:
        logger.error(f"保存视频时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/results")
async def get_results():
    """获取保存的结果列表"""
    try:
        results = []
        for file in results_dir.glob('*'):
            if file.is_file():
                results.append({
                    "filename": file.name,
                    "type": "video" if file.suffix == '.mp4' else "image",
                    "timestamp": datetime.fromtimestamp(file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                })
        return {"results": sorted(results, key=lambda x: x["timestamp"], reverse=True)}
    except Exception as e:
        logger.error(f"获取结果列表时出错: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/video_feed")
async def video_feed():
    """返回视频流"""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@router.get("/")
async def root():
    """返回HTML页面"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>YOLO实时检测</title>
        <style>
            body {
                margin: 0;
                padding: 20px;
                background-color: #f0f0f0;
            }
            .container {
                max-width: 1200px;
                margin: 0 auto;
                text-align: center;
            }
            .video-container {
                margin: 20px auto;
                max-width: 800px;
            }
            #videoFeed {
                width: 100%;
                max-height: 600px;
                object-fit: contain;
            }
            .detection-results {
                margin: 20px auto;
                max-width: 800px;
                background-color: white;
                padding: 20px;
                border-radius: 5px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            }
            table {
                width: 100%;
                border-collapse: collapse;
            }
            th, td {
                padding: 8px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }
            th {
                background-color: #f5f5f5;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>YOLO实时检测</h1>
            <div class="video-container">
                <img id="videoFeed" src="/api/video_feed" alt="视频流">
            </div>
            <div class="detection-results">
                <h2>检测结果</h2>
                <table>
                    <thead>
                        <tr>
                            <th>序号</th>
                            <th>类别</th>
                            <th>置信度</th>
                            <th>坐标位置</th>
                        </tr>
                    </thead>
                    <tbody id="detectionResults">
                    </tbody>
                </table>
            </div>
        </div>
        <script>
            const videoFeed = document.getElementById('videoFeed');
            const detectionResults = document.getElementById('detectionResults');
            
            // 处理视频流
            videoFeed.onload = function() {
                // 获取检测结果
                const detections = this.headers.get('X-Detections');
                if (detections) {
                    try {
                        const result = JSON.parse(detections);
                        updateDetectionResults(result);
                    } catch (e) {
                        console.error('解析检测结果失败:', e);
                    }
                }
                
                // 继续加载下一帧
                this.src = '/api/video_feed?' + new Date().getTime();
            };
            
            // 更新检测结果
            function updateDetectionResults(result) {
                detectionResults.innerHTML = '';
                
                if (result && result.detections) {
                    result.detections.forEach((detection, index) => {
                        const row = document.createElement('tr');
                        const [x1, y1, x2, y2] = detection.bbox;
                        const coordinates = `(${Math.round(x1)}, ${Math.round(y1)}) - (${Math.round(x2)}, ${Math.round(y2)})`;
                        const confidence = (detection.confidence * 100).toFixed(2);
                        
                        row.innerHTML = `
                            <td>${index + 1}</td>
                            <td>${detection.class_name}</td>
                            <td>${confidence}%</td>
                            <td>${coordinates}</td>
                        `;
                        detectionResults.appendChild(row);
                    });
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content) 