"""
================================================================================
  MODULE: main.py - FASTAPI BACKEND & WEBSOCKET/SSE STREAMING SERVER
================================================================================
"""

import os
import sys
import json
import uuid
import asyncio
from typing import Dict, Any, Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from service import database, rag_engine, chef_prompt

# Khởi tạo ứng dụng FastAPI
app = FastAPI(
    title="Bếp Trưởng AI - Local Culinary Chatbot",
    description="Ứng dụng Chatbot Bếp Trưởng Ẩm Thực Thông Minh với Self-Learning RAG và Ollama",
    version="2.0.0"
)

# Thiết lập thư mục static và templates
os.makedirs("./static", exist_ok=True)
os.makedirs("./templates", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Quản lý các cờ dừng (Stop Generating tokens) cho từng session
active_stop_flags: Dict[str, bool] = {}


# ==============================================================================
# PYDANTIC DATA MODELS
# ==============================================================================
class CreateSessionRequest(BaseModel):
    title: Optional[str] = "Đoạn chat mới"
    cuisine_filter: Optional[str] = "Tự động nhận diện"

class UpdateSessionRequest(BaseModel):
    title: Optional[str] = None
    cuisine_filter: Optional[str] = None

class ChatMessageRequest(BaseModel):
    session_id: str
    message: str
    cuisine_filter: Optional[str] = "Tự động nhận diện"
    model: Optional[str] = "qwen3:8b"

class StopChatRequest(BaseModel):
    session_id: str


# ==============================================================================
# 1. GIAO DIỆN WEB (UI) ROUTES
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
async def serve_index(request: Request):
    """Phục vụ trang chủ giao diện Chatbot Bếp Trưởng AI"""
    return templates.TemplateResponse(request=request, name="index.html")



# ==============================================================================
# 2. REST API CHO QUẢN LÝ PHIÊN (SESSIONS) VÀ LỊCH SỬ CHAT
# ==============================================================================
@app.get("/api/sessions")
async def get_sessions():
    """Lấy danh sách toàn bộ các phiên chat từ SQLite"""
    sessions = database.get_all_sessions()
    return {"sessions": sessions}

@app.post("/api/sessions")
async def create_new_session(req: CreateSessionRequest):
    """Tạo một phiên chat mới"""
    session_id = str(uuid.uuid4())
    session_data = database.create_session(
        session_id=session_id,
        title=req.title or "Đoạn chat mới",
        cuisine_filter=req.cuisine_filter or "Tự động nhận diện"
    )
    return {"session": session_data}

@app.get("/api/sessions/{session_id}/messages")
async def get_messages(session_id: str):
    """Lấy toàn bộ tin nhắn của một phiên chat"""
    messages = database.get_session_messages(session_id)
    return {"session_id": session_id, "messages": messages}

@app.put("/api/sessions/{session_id}")
async def update_session(session_id: str, req: UpdateSessionRequest):
    """Cập nhật tiêu đề hoặc bộ lọc phong cách ẩm thực của phiên"""
    if req.title is not None:
        database.rename_session(session_id, req.title)
    if req.cuisine_filter is not None:
        database.update_session_cuisine(session_id, req.cuisine_filter)
    return {"status": "success", "session_id": session_id}

@app.delete("/api/sessions/{session_id}")
async def remove_session(session_id: str):
    """Xóa một phiên chat và toàn bộ tin nhắn"""
    database.delete_session(session_id)
    return {"status": "success", "deleted_session_id": session_id}


# ==============================================================================
# 3. REST API CHO MÔ HÌNH VÀ KHO DỮ LIỆU CHROMADB
# ==============================================================================
@app.get("/api/models")
async def list_models():
    """Lấy danh sách các mô hình Ollama có sẵn"""
    models = chef_prompt.get_available_models()
    return {"models": models}

@app.get("/api/status")
async def get_status():
    """Lấy trạng thái số lượng món ăn trong kho ChromaDB"""
    stats = rag_engine.get_collection_stats()
    return {"chromadb": stats}


# ==============================================================================
# 4. CHAT STREAMING SSE ENDPOINT & STOP GENERATION
# ==============================================================================
@app.post("/api/chat/stop")
async def stop_generation(req: StopChatRequest):
    """Kích hoạt cờ ngắt để dừng phản hồi streaming của Ollama"""
    active_stop_flags[req.session_id] = True
    return {"status": "stop_requested", "session_id": req.session_id}


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatMessageRequest):
    """
    Endpoint SSE (Server-Sent Events) xử lý tin nhắn, thực thi Self-Learning RAG
    và stream từng token phản hồi từ Ollama về giao diện Web.
    """
    session_id = req.session_id
    user_msg = req.message.strip()
    cuisine_filter = req.cuisine_filter or "Tự động nhận diện"
    model_name = req.model or "qwen3:8b"
    
    if not user_msg:
        raise HTTPException(status_code=400, detail="Tin nhắn không được để trống")
    
    # Đặt lại cờ dừng cho session này
    active_stop_flags[session_id] = False
    
    # Lưu tin nhắn người dùng vào SQLite
    database.add_message(session_id, "user", user_msg)
    
    # Lấy lịch sử hội thoại hiện tại
    history_messages = database.get_session_messages(session_id)
    
    async def sse_event_generator():
        try:
            # 1. Kiểm tra trường hợp Lượt đầu chỉ nhập nguyên liệu mà chưa chọn phong cách
            is_raw_ingredients = rag_engine.is_ingredient_only_query(user_msg) and (len(history_messages) <= 2)
            
            if is_raw_ingredients and cuisine_filter == "Tự động nhận diện":
                ask_response = (
                    f"👋 **Chào bạn!** Bếp Trưởng AI đã nhận diện các nguyên liệu bạn đang có: **{user_msg}**.\n\n"
                    "Bạn muốn nấu theo phong cách ẩm thực nào nhỉ?\n"
                    "- 🇻🇳 **Món Việt Nam truyền thống** (Ví dụ: Kho, xào sả ớt, canh chua, rim mặn ngọt...)\n"
                    "- 🌐 **Món Quốc Tế / Á - Âu** (Hàn Quốc, Nhật Bản, Món Âu/Pasta, Món Thái...)\n\n"
                    "👉 *Bạn có thể gõ lựa chọn của bạn vào khung chat bên dưới nhé!*"
                )
                
                # Gửi event metadata
                meta_event = {
                    "event": "meta",
                    "rag_status": "DIRECT",
                    "distance_score": 0.0,
                    "web_results": []
                }
                yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"
                
                # Stream tin nhắn hướng dẫn
                for word in ask_response.split(" "):
                    yield f"data: {json.dumps({'event': 'token', 'token': word + ' '}, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.02)
                
                # Lưu vào SQLite
                database.add_message(session_id, "assistant", ask_response)
                yield f"data: {json.dumps({'event': 'done'}, ensure_ascii=False)}\n\n"
                return

            # 2. Thực thi tra cứu ChromaDB & Self-Learning RAG Pipeline
            yield f"data: {json.dumps({'event': 'status', 'message': '👨‍🍳 Bếp Trưởng đang tra cứu bí quyết nấu ăn...'}, ensure_ascii=False)}\n\n"
            
            # Chạy tra cứu RAG trong thread pool để không block asyncio loop
            loop = asyncio.get_running_loop()
            context_text, rag_status, distance_score, web_results = await loop.run_in_executor(
                None,
                rag_engine.retrieve_cooking_knowledge,
                user_msg,
                cuisine_filter
            )
            
            # Gửi event metadata về RAG Badge và kết quả tham khảo
            meta_event = {
                "event": "meta",
                "rag_status": rag_status,
                "distance_score": round(distance_score, 4),
                "web_results": web_results or []
            }
            yield f"data: {json.dumps(meta_event, ensure_ascii=False)}\n\n"
            
            # 3. Chuẩn bị Messages cho Ollama
            system_prompt = chef_prompt.CHEF_SYSTEM_PROMPT
            if context_text:
                system_prompt += f"\n\n--- DỮ LIỆU THAM KHẢO TỪ KHO TRI THỨC / WEB (CONTEXT) ---\n{context_text}\n------------------------------------------------------"
                
            ollama_messages = [{"role": "system", "content": system_prompt}]
            
            # Đưa tối đa 4 tin nhắn gần nhất vào context để giảm thiểu thời gian Prompt Evaluation
            for m in history_messages[-4:]:
                ollama_messages.append({"role": m["role"], "content": m["content"]})
                
            # 4. Stream phản hồi từ Ollama không có độ trễ nhân tạo
            full_assistant_reply = ""
            
            def check_stop():
                return active_stop_flags.get(session_id, False)
            
            token_gen = chef_prompt.stream_ollama_chat(
                model=model_name,
                messages=ollama_messages,
                stop_flag_check=check_stop
            )
            
            for token in token_gen:
                if check_stop():
                    stopped_msg = "\n\n*(Đã dừng tạo phản hồi theo yêu cầu)*"
                    full_assistant_reply += stopped_msg
                    yield f"data: {json.dumps({'event': 'token', 'token': stopped_msg}, ensure_ascii=False)}\n\n"
                    break
                
                full_assistant_reply += token
                yield f"data: {json.dumps({'event': 'token', 'token': token}, ensure_ascii=False)}\n\n"
                
            # Lưu câu trả lời hoàn chỉnh vào SQLite
            if full_assistant_reply.strip():
                database.add_message(session_id, "assistant", full_assistant_reply)
                
            yield f"data: {json.dumps({'event': 'done'}, ensure_ascii=False)}\n\n"

            
        except Exception as e:
            error_text = f"⚠️ Lỗi xử lý: {str(e)}"
            yield f"data: {json.dumps({'event': 'error', 'error': error_text}, ensure_ascii=False)}\n\n"
            if 'full_assistant_reply' in locals() and full_assistant_reply:
                database.add_message(session_id, "assistant", full_assistant_reply + f"\n\n{error_text}")
        finally:
            active_stop_flags[session_id] = False

    return StreamingResponse(sse_event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    import socket
    import sys

    def is_port_free(p: int) -> bool:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", p))
            s.close()
            return True
        except Exception:
            return False

    # Lấy port từ tham số dòng lệnh hoặc mặc định 8004
    selected_port = 8004
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        selected_port = int(sys.argv[1])
    elif not is_port_free(selected_port):
        # Nếu port 8004 đang bị Windows tạm giữ socket, tự động chuyển sang 8005
        if is_port_free(8005):
            selected_port = 8005
        elif is_port_free(8000):
            selected_port = 8000

    print(f"\n" + "="*70)
    print(f"👨‍🍳 BẾP TRƯỞNG AI - LOCAL CULINARY CHATBOT SẴN SÀNG!")
    print(f"👉 Vui lòng mở trình duyệt và truy cập: http://127.0.0.1:{selected_port}")
    print(f"="*70 + "\n")

    uvicorn.run(app, host="127.0.0.1", port=selected_port)
