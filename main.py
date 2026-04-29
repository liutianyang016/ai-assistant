from fastapi import FastAPI, HTTPException, Depends
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker
from pymilvus import MilvusClient
from pydantic import BaseModel
import json
from typing import Optional

# ====================== 1. 初始化 FastAPI ======================
app = FastAPI(title="Milvus + SQLite 双数据库接口")

# ====================== 2. SQLite 配置（历史记录 + MCP 服务器） ======================
import os
if not os.path.exists("./db"):
    os.makedirs("./db")
SQLITE_URL = "sqlite:///./db/data.db"
sqlite_engine = create_engine(SQLITE_URL, connect_args={"check_same_thread": False})
SQLiteSession = sessionmaker(autocommit=False, autoflush=False, bind=sqlite_engine)
Base = declarative_base()

# 普通文本表
class NormalData(Base):
    __tablename__ = "normal_data"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(100))
    content = Column(String(500))

# MCP 服务器配置表
class MCPServer(Base):
    __tablename__ = "mcp_servers"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    type = Column(String(20), nullable=False)
    command_url = Column(String(500), nullable=False)
    status = Column(String(20), default="未连接")

Base.metadata.create_all(bind=sqlite_engine)

# SQLite 会话依赖
def get_sqlite_db():
    db = SQLiteSession()
    try:
        yield db
    finally:
        db.close()

# ====================== 3. Milvus 配置 ======================
MILVUS_URI = "http://localhost:19530"
MILVUS_COLLECTION = "vector_data"
VECTOR_DIM = 128

# 初始化客户端
milvus_client = MilvusClient(uri=MILVUS_URI)

try:
    if not milvus_client.has_collection(MILVUS_COLLECTION):
        milvus_client.create_collection(
            collection_name=MILVUS_COLLECTION,
            dimension=VECTOR_DIM,
            auto_id=True,
            metric_type="COSINE"
        )
        print(f"✅ Milvus 集合 {MILVUS_COLLECTION} 创建成功")
except Exception as e:
    print(f"⚠️ Milvus 未启动/连接失败：{str(e)}")
    milvus_client = None

# ====================== Pydantic 模型 ======================
class VectorItem(BaseModel):
    vector: list[float]

class MCPServerCreate(BaseModel):
    name: str
    type: str
    command_url: str

class MCPServerUpdate(BaseModel):
    status: Optional[str] = None
    name: Optional[str] = None
    command_url: Optional[str] = None

# ====================== 4. SQLite 接口 ======================
@app.post("/sqlite/add", summary="添加历史记录数据")
def add_sqlite_data(title: str, content: str, db=Depends(get_sqlite_db)):
    item = NormalData(title=title, content=content)
    db.add(item)
    db.commit()
    db.refresh(item)
    return {"status": "ok", "id": item.id}

@app.get("/sqlite/list", summary="列出历史记录数据")
def list_sqlite_data(db=Depends(get_sqlite_db)):
    items = db.query(NormalData).all()
    return [{"id": i.id, "title": i.title, "content": i.content} for i in items]

# ====================== 5. MCP 服务器专属接口 ======================
@app.post("/mcp/add", summary="添加MCP服务器")
def add_mcp_server(server: MCPServerCreate, db=Depends(get_sqlite_db)):
    if not server.name or not server.command_url:
        raise HTTPException(status_code=400, detail="名称和命令/URL不能为空")
    db_server = MCPServer(**server.model_dump(), status="未连接")
    db.add(db_server)
    db.commit()
    return {"status": "ok", "msg": f"已添加服务器: {server.name}"}

@app.get("/mcp/list", summary="列出所有MCP服务器")
def list_mcp_servers(db=Depends(get_sqlite_db)):
    servers = db.query(MCPServer).all()
    return [{"ID": s.id, "名称": s.name, "类型": s.type, "地址/命令": s.command_url, "状态": s.status} for s in servers]

@app.patch("/mcp/update/{server_id}", summary="更新MCP服务器")
def update_mcp_server(server_id: int, server: MCPServerUpdate, db=Depends(get_sqlite_db)):
    db_server = db.query(MCPServer).filter(MCPServer.id == server_id).first()
    if not db_server:
        raise HTTPException(status_code=404, detail="服务器不存在")
    update_data = server.model_dump(exclude_unset=True)
    for k, v in update_data.items():
        setattr(db_server, k, v)
    db.commit()
    return {"status": "ok", "msg": f"服务器 {server_id} 已更新"}

@app.delete("/mcp/delete/{server_id}", summary="删除MCP服务器")
def delete_mcp_server(server_id: int, db=Depends(get_sqlite_db)):
    db_server = db.query(MCPServer).filter(MCPServer.id == server_id).first()
    if not db_server:
        raise HTTPException(status_code=404, detail="服务器不存在")
    db.delete(db_server)
    db.commit()
    return {"status": "ok", "msg": f"已删除ID为 {server_id} 的服务器"}

# ====================== 6. Milvus 接口（增加空值判断，避免崩溃） ======================
@app.post("/milvus/insert", summary="插入向量")
def insert_milvus(item: VectorItem):
    if not milvus_client:
        raise HTTPException(status_code=500, detail="Milvus 未连接")
    if len(item.vector) != VECTOR_DIM:
        raise HTTPException(status_code=400, detail=f"向量必须是 {VECTOR_DIM} 维")
    res = milvus_client.insert(collection_name=MILVUS_COLLECTION, data=[{"vector": item.vector}])
    return {"status": "ok", "ids": list(res["ids"])}

@app.post("/milvus/search", summary="查询向量")
def search_milvus(item: VectorItem, topk: int = 5):
    if not milvus_client:
        raise HTTPException(status_code=500, detail="Milvus 未连接")
    if len(item.vector) != VECTOR_DIM:
        raise HTTPException(status_code=400, detail=f"向量必须是 {VECTOR_DIM} 维")
    results = milvus_client.search(collection_name=MILVUS_COLLECTION, data=[item.vector], limit=topk)
    return json.loads(json.dumps(results))