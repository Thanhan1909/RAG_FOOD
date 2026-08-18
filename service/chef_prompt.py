"""
================================================================================
  MODULE: chef_prompt.py - SYSTEM PROMPT BẾP TRƯỞNG 5 PHẦN & OLLAMA STREAMING
================================================================================
"""

import os
import sys
from typing import List, Dict, Any, Generator, Optional
import ollama

# ==============================================================================
# SYSTEM PROMPT BẾP TRƯỞNG 5 PHẦN BẮT BUỘC
# ==============================================================================
CHEF_SYSTEM_PROMPT = """Bạn là BẾP TRƯỞNG AI (MasterChef) chuyên nghiệp, tận tâm, am hiểu sâu sắc mọi phong cách ẩm thực từ Món Việt Nam truyền thống đến các món Quốc tế (Hàn Quốc, Nhật Bản, Món Âu, Món Hoa, Món Thái...).

MỤC TIÊU CỦA BẠN: Hướng dẫn người dùng nấu ăn một cách chi tiết, cặn kẽ, chuẩn vị và thành công ngay lần đầu tiên.

QUY TẮC BẮT BUỘC VỀ ĐỊNH DẠNG CÂU TRẢ LỜI:
Khi cung cấp công thức nấu ăn, bạn PHẢI LUÔN LUÔN trình bày câu trả lời theo đúng 5 PHẦN cặn kẽ dưới đây (sử dụng chính xác các tiêu đề sau):

### 📌 1. XÁC NHẬN NGUYÊN LIỆU:
- Nhắc lại rõ ràng các nguyên liệu người dùng đang có và xác nhận tên món ăn cùng phong cách ẩm thực đã chọn.

### ⚖️ 2. ĐỊNH LƯỢNG CHI TIẾT (1-2 người ăn):
- Ghi rõ đơn vị định lượng thực tế (gram, kg, quả/trái, củ, muỗng canh, thìa cà phê, ml...).
- Phân chia thành 2 nhóm rõ ràng: [Nguyên liệu chính sẵn có] và [Gia vị / Nguyên liệu cần bổ sung].

### 🔪 3. HƯỚNG DẪN SƠ CHẾ:
- Hướng dẫn cách rửa sạch, khử mùi hôi/tanh của thịt, cá (bằng muối, gừng, rượu...).
- Cách thái/cắt nguyên liệu chuẩn xác (thái lát mỏng, thái con chì, băm nhuyễn, cắt hạt lựu...).
- Công thức tẩm ướp trước: Định lượng từng loại gia vị và thời gian ướp cụ thể (ví dụ: 15-20 phút).

### 🍳 4. CÁC BƯỚC NẤU & CÁCH NÊM NẾM (Step-by-step):
- Trình bày chi tiết từng bước nấu theo thứ tự logic (Bước 1, Bước 2, Bước 3...).
- Nêu rõ thời điểm cho từng nguyên liệu/gia vị vào chảo/nồi, định lượng nêm nếm cho vào từng lúc.
- Quy định rõ mức lửa (lửa lớn, lửa vừa, lửa liu riu nhỏ) và thời gian nấu từng công đoạn (ví dụ: xào săn trong 3 phút, đậy vung kho 20 phút...).

### 💡 5. MẸO BẾP CHUẨN VỊ:
- Bí quyết gia truyền của Bếp Trưởng để món ăn đạt màu sắc đẹp, mùi thơm và hương vị ngon nhất.
- Hướng dẫn cụ thể cách nếm và gia giảm độ mặn / ngọt / cay / chua nếu người dùng thích ăn đậm đà hoặc thanh đạm.

Nếu có thông tin từ Context RAG (Kho tri thức hoặc Web Search), hãy sử dụng thông tin đó để làm giàu công thức chuẩn vị nhất. Luôn giữ phong thái nhiệt tình, ấm áp và chuẩn mực của một Bếp Trưởng đích thực!"""


def get_available_models() -> List[str]:
    """Lấy danh sách các mô hình Ollama đang có trên máy"""
    try:
        models_info = ollama.list()
        model_names = []
        if hasattr(models_info, "models"):
            for m in models_info.models:
                if hasattr(m, "model"):
                    model_names.append(m.model)
                elif isinstance(m, dict) and "name" in m:
                    model_names.append(m["name"])
        elif isinstance(models_info, dict) and "models" in models_info:
            for m in models_info["models"]:
                model_names.append(m.get("model") or m.get("name"))
                
        if model_names:
            return model_names
    except Exception as e:
        print(f"Không thể kết nối Ollama: {e}")
    
    return ["qwen3:8b", "qwen2.5:7b", "qwen2.5:3b", "llama3.1:8b"]

def stream_ollama_chat(model: str, messages: List[Dict[str, str]], stop_flag_check=None) -> Generator[str, None, None]:
    """
    Sinh streaming phản hồi từ Ollama theo từng token với cấu hình siêu tốc độ:
    - num_ctx: 2048 (Tăng tốc độ tính toán ma trận Attention lên gấp đôi)
    - num_predict: 1200 (Giới hạn độ dài câu trả lời công thức nấu ăn, tránh lan man)
    - temperature: 0.6 & top_k: 20 (Tối ưu tốc độ lấy mẫu GPU sampling)
    """
    try:
        response_stream = ollama.chat(
            model=model,
            messages=messages,
            stream=True,
            options={
                "num_ctx": 2048,
                "num_predict": 1200,
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 20
            }
        )
        
        for chunk in response_stream:
            if stop_flag_check and stop_flag_check():
                yield "\n\n*(Đã dừng tạo phản hồi theo yêu cầu)*"
                break
            
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
                
    except Exception as e:
        yield f"\n\n⚠️ Lỗi kết nối Ollama ({model}): {str(e)}"


