"""
================================================================================
  MODULE: database.py - QUẢN LÝ LỊCH SỬ CHAT VÀ PHIÊN TRÒ CHUYỆN (SQLITE)
================================================================================
"""

import os
import sqlite3
import datetime
from typing import List, Dict, Any, Optional

def detect_db_path() -> str:
    """Tự động phát hiện vị trí file SQLite chat_history.db"""
    candidate_paths = [
        "./service/database/chat_history.db",
        "./chat_history.db"
    ]
    for p in candidate_paths:
        if os.path.exists(p):
            return p
    # Mặc định lưu trong service/database/ nếu thư mục tồn tại, hoặc thư mục gốc
    if os.path.exists("./service/database"):
        return "./service/database/chat_history.db"
    return "./chat_history.db"

DB_PATH = detect_db_path()

def init_db(db_path: str = DB_PATH):
    """Khởi tạo cơ sở dữ liệu SQLite theo đúng schema yêu cầu"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Bảng conversations theo đúng đặc tả
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            date TEXT,
            role TEXT,
            content TEXT
        );
    """)
    
    # Bảng sessions để quản lý danh sách và tiêu đề phiên chat
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            cuisine_filter TEXT,
            created_at TEXT,
            updated_at TEXT
        );
    """)
    
    conn.commit()
    conn.close()

def create_session(session_id: str, title: str = "Đoạn chat mới", cuisine_filter: str = "Tự động nhận diện", db_path: str = DB_PATH) -> Dict[str, Any]:
    """Tạo một phiên chat mới"""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO sessions (session_id, title, cuisine_filter, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
    """, (session_id, title, cuisine_filter, now, now))
    conn.commit()
    conn.close()
    return {
        "session_id": session_id,
        "title": title,
        "cuisine_filter": cuisine_filter,
        "created_at": now,
        "updated_at": now
    }

def get_all_sessions(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Lấy danh sách các phiên trò chuyện, sắp xếp theo thời gian cập nhật mới nhất"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT session_id, title, cuisine_filter, created_at, updated_at
        FROM sessions
        ORDER BY updated_at DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    
    sessions = []
    for r in rows:
        sessions.append({
            "session_id": r[0],
            "title": r[1] or "Đoạn chat không tên",
            "cuisine_filter": r[2] or "Tự động nhận diện",
            "created_at": r[3],
            "updated_at": r[4]
        })
    return sessions

def get_session_messages(session_id: str, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Lấy toàn bộ lịch sử tin nhắn của một phiên chat"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, session_id, date, role, content
        FROM conversations
        WHERE session_id = ?
        ORDER BY id ASC
    """, (session_id,))
    rows = cursor.fetchall()
    conn.close()
    
    messages = []
    for r in rows:
        messages.append({
            "id": r[0],
            "session_id": r[1],
            "date": r[2],
            "role": r[3],
            "content": r[4]
        })
    return messages

def add_message(session_id: str, role: str, content: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    """Thêm một tin nhắn mới vào SQLite và cập nhật updated_at của session"""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT INTO conversations (session_id, date, role, content)
        VALUES (?, ?, ?, ?)
    """, (session_id, now, role, content))
    
    # Cập nhật updated_at của session
    cursor.execute("""
        UPDATE sessions
        SET updated_at = ?
        WHERE session_id = ?
    """, (now, session_id))
    
    # Tự động đặt tên cho session từ tin nhắn đầu tiên của user nếu tên còn là mặc định
    if role == "user":
        cursor.execute("SELECT title FROM sessions WHERE session_id = ?", (session_id,))
        res = cursor.fetchone()
        if res and (res[0] == "Đoạn chat mới" or not res[0]):
            clean_title = content.strip().replace("\n", " ")
            if len(clean_title) > 30:
                clean_title = clean_title[:28] + "..."
            cursor.execute("UPDATE sessions SET title = ? WHERE session_id = ?", (clean_title, session_id))
            
    conn.commit()
    conn.close()
    return {"session_id": session_id, "role": role, "content": content, "date": now}

def rename_session(session_id: str, new_title: str, db_path: str = DB_PATH) -> bool:
    """Đổi tên một phiên chat"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE sessions SET title = ? WHERE session_id = ?", (new_title.strip(), session_id))
    conn.commit()
    conn.close()
    return True

def delete_session(session_id: str, db_path: str = DB_PATH) -> bool:
    """Xóa một phiên chat và toàn bộ tin nhắn liên quan"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()
    return True

def update_session_cuisine(session_id: str, cuisine_filter: str, db_path: str = DB_PATH) -> bool:
    """Cập nhật bộ lọc ẩm thực của phiên chat"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("UPDATE sessions SET cuisine_filter = ? WHERE session_id = ?", (cuisine_filter, session_id))
    conn.commit()
    conn.close()
    return True

# Tự động khởi tạo DB khi import
init_db()
