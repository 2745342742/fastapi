from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, create_engine, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime, timedelta
from typing import Dict, Any, Generator
import os
from pathlib import Path
from sqlalchemy import inspect

# 确保数据目录存在
os.makedirs('data', exist_ok=True)

# 创建数据库连接
SQLALCHEMY_DATABASE_URL = "sqlite:///data/detection.db"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={
        "check_same_thread": False,  # SQLite需要这个参数
        "timeout": 30,  # 连接超时时间
    },
    pool_pre_ping=True,  # 启用连接池预检
    pool_recycle=3600,   # 连接池回收时间
    pool_size=5,         # 连接池大小
    max_overflow=10,     # 最大溢出连接数
    echo=True           # 启用SQL日志
)

# 创建会话工厂
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False  # 防止提交后对象过期
)

# 创建基类
Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    password = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.now, nullable=False)
    last_login_time = Column(DateTime, nullable=True)  # 添加最后登录时间字段

    def __repr__(self) -> str:
        return f"<User(id={self.id}, username={self.username})>"

class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)  # 添加用户ID外键
    filename = Column(String, index=True)
    detection_time = Column(DateTime, default=datetime.now, nullable=False)
    detections = Column(JSON, nullable=False)  # 存储检测结果的JSON数据
    is_video = Column(Boolean, default=False)  # 是否为视频检测
    frame_number = Column(Integer, nullable=True)  # 视频帧号
    video_timestamp = Column(Float, nullable=True)  # 视频时间戳（秒）
    has_significant_change = Column(Boolean, default=True)  # 是否有显著变化

    def __repr__(self) -> str:
        return f"<DetectionRecord(id={self.id}, filename={self.filename}, time={self.detection_time})>"

class AlertRecord(Base):
    __tablename__ = "alert_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)  # 添加用户ID外键
    filename = Column(String, index=True)
    alert_time = Column(DateTime, default=datetime.now, nullable=False)
    alert_type = Column(String, nullable=False)  # 'danger' 或 'warning'
    alert_message = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    is_video = Column(Boolean, default=False)  # 是否为视频检测
    frame_number = Column(Integer, nullable=True)  # 视频帧号
    video_timestamp = Column(Float, nullable=True)  # 视频时间戳（秒）
    is_processed = Column(Boolean, default=False)  # 是否已处理
    processed_time = Column(DateTime, nullable=True)  # 处理时间

    def __repr__(self) -> str:
        return f"<AlertRecord(id={self.id}, alert_type={self.alert_type})>"

# 创建所有表
def init_db():
    try:
        # 创建新表
        Base.metadata.create_all(bind=engine)
        print("数据库表创建成功")
        
        # 验证表结构
        with engine.connect() as conn:
            inspector = inspect(engine)
            tables = inspector.get_table_names()
            print(f"数据库中的表: {tables}")
            for table in tables:
                columns = [col['name'] for col in inspector.get_columns(table)]
                print(f"表 {table} 的列: {columns}")
    except Exception as e:
        print(f"数据库表创建失败: {str(e)}")
        raise

# 数据库迁移函数
def migrate_db():
    try:
        # 删除旧的login_records表
        with engine.connect() as conn:
            inspector = inspect(engine)
            if 'login_records' in inspector.get_table_names():
                conn.execute("DROP TABLE login_records")
                print("已删除旧的login_records表")
            
            # 检查users表是否有last_login_time列
            if 'users' in inspector.get_table_names():
                columns = [col['name'] for col in inspector.get_columns('users')]
                if 'last_login_time' not in columns:
                    conn.execute("ALTER TABLE users ADD COLUMN last_login_time DATETIME")
                    print("已添加last_login_time列到users表")
    except Exception as e:
        print(f"数据库迁移失败: {str(e)}")
        raise

# 初始化数据库
init_db()
# 执行数据库迁移
migrate_db()

def get_db() -> Generator[Session, None, None]:
    """
    获取数据库会话
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        print(f"数据库连接失败: {str(e)}")
        db.rollback()
        raise
    finally:
        db.close() 