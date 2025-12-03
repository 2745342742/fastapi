from fastapi import FastAPI, Request, UploadFile, File, Depends, Body, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse, RedirectResponse, Response
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
from fastapi.templating import Jinja2Templates
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from api.detection import router as detection_router
import os
import logging
from pathlib import Path
import json
from fastapi.exceptions import HTTPException
import cv2
import numpy as np
import time
from sqlalchemy.orm import Session
from models import User, get_db, DetectionRecord, AlertRecord
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from sqlalchemy import func
from ultralytics import YOLO
import base64
from passlib.context import CryptContext
from jose import jwt, JWTError

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 密码加密上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# JWT 配置
SECRET_KEY = "your-secret-key-here"  # 在生产环境中应该使用环境变量
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# 会话配置
SESSION_COOKIE_NAME = "session_token"
SESSION_COOKIE_SECURE = True
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "lax"
SESSION_COOKIE_MAX_AGE = 30 * 60  # 30分钟

# 创建FastAPI应用
app = FastAPI(
    title="YOLO目标检测系统",
    description="基于FastAPI的工地危险行为检测系统",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 获取当前文件所在目录的绝对路径
current_dir = Path(__file__).parent

# 创建静态文件目录
static_dir = current_dir / "static"
static_dir.mkdir(exist_ok=True)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 挂载训练结果目录
runs_dir = current_dir / "runs"
app.mount("/runs", StaticFiles(directory=str(runs_dir)), name="runs")

# 配置模板
templates = Jinja2Templates(directory=str(static_dir))

# 包含路由
app.include_router(
    detection_router,
    prefix="/api",
    tags=["目标检测"],
    responses={404: {"description": "Not found"}},
)

# OAuth2 密码Bearer
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")

# 密码验证函数
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

# 密码哈希函数
def get_password_hash(password):
    return pwd_context.hash(password)

# 创建访问令牌
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    try:
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt
    except Exception as e:
        logger.error(f"Error creating access token: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating access token: {str(e)}"
        )

# 获取当前用户
async def get_current_user(
    request: Request,
    db: Session = Depends(get_db)
):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    try:
        # 从Cookie获取token
        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not token:
            raise credentials_exception
            
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
            
        # 检查 token 是否过期
        if datetime.utcnow() > datetime.fromtimestamp(payload.get("exp")):
            raise credentials_exception
            
        user = db.query(User).filter(User.username == username).first()
        if user is None:
            raise credentials_exception
        return user
    except JWTError as e:
        logger.error(f"JWT decode error: {str(e)}")
        raise credentials_exception

# 根路由重定向到登录页面
@app.get("/")
async def root():
    return RedirectResponse(url="/static/login.html")

# 注册端点
@app.post("/api/auth/register")
async def register(request: Request, db: Session = Depends(get_db)):
    try:
        # 获取请求数据
        data = await request.json()
        username = data.get("username")
        password = data.get("password")
        
        logger.info(f"Registration attempt for username: {username}")
        
        if not username or not password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="用户名和密码不能为空"
            )
        
        # 检查用户名是否已存在
        existing_user = db.query(User).filter(User.username == username).first()
        if existing_user:
            logger.warning(f"Username already exists: {username}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="用户名已存在，请选择其他用户名"
            )
        
        # 创建新用户
        hashed_password = get_password_hash(password)
        new_user = User(username=username, password=hashed_password)
        db.add(new_user)
        db.commit()
        
        # 验证用户是否成功创建
        created_user = db.query(User).filter(User.username == username).first()
        if created_user:
            logger.info(f"User {username} registered successfully with ID: {created_user.id}")
            return JSONResponse(content={"message": "用户注册成功"})
        else:
            logger.error(f"Failed to create user: {username}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="用户创建失败，请稍后重试"
            )
    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="注册失败，请稍后重试"
        )

# 登录端点
@app.post("/api/auth/login")
async def login(
    response: Response,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):
    try:
        logger.info(f"尝试登录用户: {form_data.username}")
        
        # 查询用户
        user = db.query(User).filter(User.username == form_data.username).first()
        if not user:
            logger.warning(f"用户不存在: {form_data.username}")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "用户名不存在"}
            )
        
        # 验证密码
        if not verify_password(form_data.password, user.password):
            logger.warning(f"密码错误: {form_data.username}")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "密码错误，请重新输入"}
            )
        
        # 更新最后登录时间
        user.last_login_time = datetime.now()
        db.commit()
        
        # 创建访问令牌
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": user.username}, expires_delta=access_token_expires
        )
        
        # 设置安全Cookie
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=access_token,
            max_age=SESSION_COOKIE_MAX_AGE,
            secure=SESSION_COOKIE_SECURE,
            httponly=SESSION_COOKIE_HTTPONLY,
            samesite=SESSION_COOKIE_SAMESITE,
            path="/"
        )
        
        logger.info(f"用户登录成功: {form_data.username}")
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60
        }
    except Exception as e:
        logger.error(f"登录错误: {str(e)}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "登录失败，请稍后重试"}
        )

# 验证令牌端点
@app.get("/api/auth/verify")
async def verify_token(current_user: User = Depends(get_current_user)):
    return {"username": current_user.username}

# 获取当前用户信息端点
@app.get("/api/auth/me")
async def read_users_me(current_user: User = Depends(get_current_user)):
    return {"username": current_user.username}

# 保护主页路由
@app.get("/static/index.html")
async def protected_index(current_user: User = Depends(get_current_user)):
    return FileResponse("static/index.html")

# 加载YOLO模型
model = YOLO('runs/detect/my_train3/weights/best.pt')

# 添加图片处理相关的常量
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_TYPES = {'image/jpeg', 'image/png', 'image/jpg'}
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="YOLO目标检测系统 API文档",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
    )

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.get("/api/auth/last-login")
async def get_last_login(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        return {
            "last_login": current_user.last_login_time.isoformat() if current_user.last_login_time else None,
            "username": current_user.username
        }
    except Exception as e:
        logger.error(f"获取最后登录时间失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="获取最后登录时间失败，请稍后重试"
        )

# 添加 token 刷新端点
@app.post("/api/auth/refresh")
async def refresh_token(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        # 创建新的访问令牌
        access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": current_user.username}, expires_delta=access_token_expires
        )
        
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60
        }
    except Exception as e:
        logger.error(f"刷新令牌失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="刷新令牌失败"
        )

# 修改登出端点
@app.post("/api/auth/logout")
async def logout(response: Response):
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/"
    )
    return {"message": "成功退出登录"}

# 获取检测记录
@app.get("/api/records/detection")
async def get_detection_records(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        records = db.query(DetectionRecord).filter(
            DetectionRecord.user_id == current_user.id
        ).order_by(DetectionRecord.detection_time.desc()).all()
        
        return {
            "records": [
                {
                    "id": record.id,
                    "filename": record.filename,
                    "detection_time": record.detection_time,
                    "detections": record.detections,
                    "is_video": record.is_video,
                    "frame_number": record.frame_number,
                    "video_timestamp": record.video_timestamp
                }
                for record in records
            ]
        }
    except Exception as e:
        logger.error(f"获取检测记录失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="获取检测记录失败，请稍后重试"
        )

# 获取报警记录
@app.get("/api/records/alert")
async def get_alert_records(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        records = db.query(AlertRecord).filter(
            AlertRecord.user_id == current_user.id
        ).order_by(AlertRecord.alert_time.desc()).all()
        
        return {
            "records": [
                {
                    "id": record.id,
                    "filename": record.filename,
                    "alert_time": record.alert_time,
                    "alert_type": record.alert_type,
                    "alert_message": record.alert_message,
                    "confidence": record.confidence,
                    "is_video": record.is_video,
                    "frame_number": record.frame_number,
                    "video_timestamp": record.video_timestamp,
                    "is_processed": record.is_processed,
                    "processed_time": record.processed_time
                }
                for record in records
            ]
        }
    except Exception as e:
        logger.error(f"获取报警记录失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="获取报警记录失败，请稍后重试"
        )

# 创建检测记录
@app.post("/api/records/detection")
async def create_detection_record(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        data = await request.json()
        record = DetectionRecord(
            user_id=current_user.id,
            filename=data.get("filename"),
            detections=data.get("detections"),
            is_video=data.get("is_video", False),
            frame_number=data.get("frame_number"),
            video_timestamp=data.get("video_timestamp")
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return {"id": record.id}
    except Exception as e:
        logger.error(f"创建检测记录失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="创建检测记录失败，请稍后重试"
        )

# 创建报警记录
@app.post("/api/records/alert")
async def create_alert_record(
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        data = await request.json()
        record = AlertRecord(
            user_id=current_user.id,
            filename=data.get("filename"),
            alert_type=data.get("alert_type"),
            alert_message=data.get("alert_message"),
            confidence=data.get("confidence"),
            is_video=data.get("is_video", False),
            frame_number=data.get("frame_number"),
            video_timestamp=data.get("video_timestamp")
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return {"id": record.id}
    except Exception as e:
        logger.error(f"创建报警记录失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="创建报警记录失败，请稍后重试"
        )

# 处理报警记录
@app.post("/api/records/alert/{alert_id}/process")
async def process_alert_record(
    alert_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    try:
        record = db.query(AlertRecord).filter(
            AlertRecord.id == alert_id,
            AlertRecord.user_id == current_user.id
        ).first()
        
        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="报警记录不存在"
            )
        
        record.is_processed = True
        record.processed_time = datetime.now()
        db.commit()
        return {"message": "报警记录已处理"}
    except Exception as e:
        logger.error(f"处理报警记录失败: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="处理报警记录失败，请稍后重试"
        )

if __name__ == "__main__":
    import uvicorn
    try:
        logger.info("启动服务器...")
        uvicorn.run(
            "main:app",
            host="127.0.0.1",
            port=8001,
            reload=True,
            log_level="info"
        )
    except Exception as e:
        logger.error(f"服务器启动失败: {str(e)}")