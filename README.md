# 👨‍🍳 MasterChef AI - Local Culinary Chatbot (Self-Learning RAG)

Ứng dụng Web Chatbot Bếp Trưởng Ẩm Thực Thông Minh chạy cục bộ (Local) 100% riêng tư và bảo mật, kết hợp sức mạnh của **FastAPI**, mô hình ngôn ngữ lớn **Ollama (qwen3:8b / qwen2.5:7b)**, cơ sở dữ liệu vector **ChromaDB** với cơ chế **Self-Learning RAG** tự động học món mới từ Internet, và lưu trữ lịch sử đa phiên bằng **SQLite**.

---

## 🏗️ Kiến Trúc Hệ Thống (Modular Architecture)

Dự án được chia tách thành các module Python độc lập, rõ ràng và dễ bảo trì:

```
d:\Du_Lieu_Hoc\RAG_FOOD\
│
├── database.py                 # Module quản lý SQLite (conversations & sessions)
├── rag_engine.py               # Module Self-Learning RAG, ChromaDB, DDGS & Background Learner
├── chef_prompt.py              # Module System Prompt Bếp Trưởng 5 Phần & Ollama Streaming
├── main.py                     # FastAPI Backend Server & SSE Streaming API
│
├── templates/
│   └── index.html              # Giao diện Web Bếp Trưởng AI Hiện Đại
├── static/
│   ├── style.css               # Design System: Dark/Warm Theme, Glassmorphism, Micro-animations
│   └── app.js                  # Frontend Controller: SSE Streaming, Session, Stop Generating
│
├── requirements.txt            # Danh sách thư viện Python
├── step.txt                    # Hướng dẫn chạy từng bước qua Terminal
├── README.md                   # Tài liệu chi tiết dự án
├── .gitignore                  # Cấu hình bỏ qua DB & Cache khi đẩy lên GitHub
│
├── chat_history.db             # Cơ sở dữ liệu SQLite lưu lịch sử chat
└── chroma_cooking_db/          # Vector Store ChromaDB tri thức món ăn
```

---

## 🌟 Tính Năng Nổi Bật

1. **🎨 Giao Diện Web Độc Lập Hiện Đại (UI/UX):**
   - **Sidebar:** Quản lý đa phiên trò chuyện (Tạo mới, Đổi tên, Xóa), bộ lọc phong cách ẩm thực (`Tự động nhận diện`, `Chỉ Món Việt Nam 🇻🇳`, `Chỉ Món Khác/Quốc Tế 🌐`), bộ chọn mô hình Ollama linh hoạt, thống kê số lượng công thức trong kho ChromaDB.
   - **Main Chat:** Hiển thị tin nhắn mượt mà với Avatar Bếp Trưởng `👨‍🍳` và User `👤`. Hiển thị badge độ tương đồng RAG (`distance_score`) và nguồn tri thức (`⚡ ChromaDB` vs `🌐 DuckDuckGo`).
   - **Nút "Dừng Phản Hồi" (Stop Generating):** Cho phép ngắt luồng streaming của Ollama ngay lập tức khi đang tạo câu trả lời.
   - **Footer:** Khung nhập liệu `chat_input` cố định tại đáy màn hình.

2. **🗄️ Lưu Trữ & Quản Lý Lịch Sử Chat (SQLite):**
   - Lưu trữ tại `./chat_history.db` với cấu trúc chuẩn:
     `conversations(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, date TEXT, role TEXT, content TEXT)`.
   - Quản lý phiên qua bảng `sessions(session_id, title, cuisine_filter, created_at, updated_at)`.

3. **🧠 Cơ Chế Self-Learning RAG & Tra Cứu Thông Minh (ChromaDB):**
   - **Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` tối ưu cho đa ngôn ngữ (Tiếng Việt, Anh, v.v.).
   - **Xử lý lượt đầu:** Tự động phát hiện khi người dùng chỉ nhập nguyên liệu để gợi ý phong cách món phù hợp.
   - **Ngưỡng Distance Score ($0.45$):**
     - `distance <= 0.45` (**RAG HIT**): Trích xuất công thức có sẵn trong kho ChromaDB.
     - `distance > 0.45` (**RAG MISS**): Tự động kích hoạt Fallback tìm kiếm web `ddgs` (DuckDuckGo Search) để lấy công thức thực tế mới nhất.
   - **Tự học món mới (Background Thread):** Khởi chạy luồng nền (`threading.Thread`) để trích xuất và nạp món mới vào `./chroma_cooking_db` mà không gây nghẽn UI.
   - **Hỗ trợ nạp dữ liệu từ Kaggle:** Tự động nhận diện thư mục dữ liệu chunking từ Kaggle (`./kaggle/working/chroma_cooking_db` hoặc `./chromadb`).

4. **📜 System Prompt Bếp Trưởng 5 Phần Bắt Buộc:**
   - AI luôn cấu trúc câu trả lời theo đúng 5 phần chi tiết:
     - `### 📌 1. XÁC NHẬN NGUYÊN LIỆU`
     - `### ⚖️ 2. ĐỊNH LƯỢNG CHI TIẾT (1-2 người ăn)`
     - `### 🔪 3. HƯỚNG DẪN SƠ CHẾ`
     - `### 🍳 4. CÁC BƯỚC NẤU & CÁCH NÊM NẾM (Step-by-step)`
     - `### 💡 5. MẸO BẾP CHUẨN VỊ`

---

## 🚀 Hướng Dẫn Cài Đặt & Khởi Chạy

### 1. Cài đặt thư viện:
```bash
pip install -r requirements.txt
```

### 2. Tải và chạy mô hình Ollama:
```bash
# Kiểm tra Ollama
ollama list

# Tải mô hình Qwen nếu chưa có
ollama pull qwen3:8b
# hoặc: ollama pull qwen2.5:7b
```

### 3. Khởi chạy ứng dụng Web:
```bash
python main.py
# hoặc:
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
Sau đó mở trình duyệt và truy cập: `http://localhost:8000`.
