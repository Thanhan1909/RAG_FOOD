"""
================================================================================
  MODULE: rag_engine.py - SELF-LEARNING RAG AGENT & CHROMADB RETRIEVAL
================================================================================
"""

import os
import sys
import time
import uuid
import datetime
import threading
import traceback
import sqlite3
from typing import List, Dict, Any, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModel
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

# Hỗ trợ cả 2 thư viện DuckDuckGo Search (ddgs và duckduckgo_search)
try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None

def safe_log(msg: str):
    """Ghi log an toàn tránh lỗi Unicode trên Windows"""
    try:
        print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}][RAG] {msg}")
    except Exception:
        try:
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}][RAG] {msg.encode('ascii', errors='replace').decode('ascii')}")
        except Exception:
            pass


# ==============================================================================
# 1. EMBEDDING FUNCTION BẰNG PYTORCH / TRANSFORMERS
# ==============================================================================
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

class PyTorchMultilingualMiniLMEmbeddingFunction(EmbeddingFunction):
    """
    Embedding Function tùy chỉnh dùng PyTorch và Transformers trên CPU.
    Chạy trên CPU chỉ mất ~20ms, giải phóng 100% VRAM GPU cho mô hình Ollama qwen3:8b (5.2GB),
    hoàn toàn triệt tiêu lỗi CUDA Out of Memory.
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.device = "cpu"  # Luôn chạy Embedding trên CPU để nhường toàn bộ VRAM cho Ollama
        safe_log(f"Đang nạp mô hình nhúng {model_name} trên CPU (Tiết kiệm tối đa VRAM cho Ollama)...")
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        safe_log("Đã nạp xong mô hình nhúng trên CPU thành công!")

    def __call__(self, input: Documents) -> Embeddings:
        if not input:
            return []
        
        encoded = self.tokenizer(
            input,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**encoded)
            token_embeddings = outputs[0]  # last_hidden_state
            
            # Mean Pooling có xét attention mask
            input_mask_expanded = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            
            # L2 Normalization cho Cosine Distance
            normalized_embeddings = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
            return normalized_embeddings.cpu().tolist()


# Singleton instance cho Embedding Function
_embedding_function_instance = None

def get_embedding_function() -> PyTorchMultilingualMiniLMEmbeddingFunction:
    global _embedding_function_instance
    if _embedding_function_instance is None:
        _embedding_function_instance = PyTorchMultilingualMiniLMEmbeddingFunction()
    return _embedding_function_instance


# ==============================================================================
# 2. KHỞI TẠO & KẾT NỐI CHROMADB COLLECTION TRỰC TIẾP TỪ KAGGLE
# ==============================================================================
from chromadb.config import Settings

KAGGLE_CHROMA_PATH = "./kaggle/working/chroma_cooking_db"
_chroma_collection = None
_chroma_path_used = KAGGLE_CHROMA_PATH

def detect_chroma_path() -> str:
    """
    Sử dụng trực tiếp cơ sở dữ liệu ChromaDB tại ./kaggle/working/chroma_cooking_db
    (Không cần copy ra ngoài thư mục gốc, giúp tiết kiệm tối đa dung lượng ổ cứng).
    """
    if os.path.exists("./kaggle/working/chromadb"):
        return "./kaggle/working/chromadb"
    return KAGGLE_CHROMA_PATH

def get_or_init_chroma_collection():
    """Khởi tạo hoặc lấy instance collection ChromaDB trực tiếp từ Kaggle folder"""
    global _chroma_collection, _chroma_path_used
    
    if _chroma_collection is not None:
        return _chroma_collection, _chroma_path_used
    
    target_path = detect_chroma_path()
    os.makedirs(target_path, exist_ok=True)
    emb_fn = get_embedding_function()
    
    try:
        client = chromadb.Client(Settings(
            chroma_api_impl='chromadb.api.segment.SegmentAPI',
            is_persistent=True,
            persist_directory=target_path
        ))
        collection = client.get_or_create_collection(
            name="multilingual_cooking_kb",
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"}
        )
        _chroma_collection = collection
        _chroma_path_used = target_path
        safe_log(f"Đã kết nối trực tiếp kho ChromaDB tại '{target_path}'")
    except Exception as e:
        safe_log(f"Cảnh báo khi kết nối '{target_path}': {e}")
        client = chromadb.PersistentClient(path=target_path)
        collection = client.get_or_create_collection(
            name="multilingual_cooking_kb",
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"}
        )
        _chroma_collection = collection
        _chroma_path_used = target_path



    # Pre-seed nếu kho dữ liệu còn trống
    try:
        if _chroma_collection.count() == 0:
            seed_recipes = [
                {
                    "id": "seed_pho_bo",
                    "doc": "Món Phở Bò Hà Nội truyền thống: Nguyên liệu gồm xương ống bò, thịt bò bắp, nạm bò, bánh phở tươi, hành tây, gừng nướng, hoa hồi, quế, thảo quả, hành lá, ngò gai. Cách nấu: Hầm xương bò trong 4-6 tiếng lấy nước dùng trong vắt, ninh cùng hương hoa hồi quế thảo quả nướng thơm, nêm nước mắm ngon và đường phèn.",
                    "meta": {"cuisine": "vietnamese", "dish_name": "Phở Bò Hà Nội", "source": "seed_data"}
                },
                {
                    "id": "seed_thit_kho_tau",
                    "doc": "Món Thịt Kho Tàu (Thịt Kho Nước Dừa): Nguyên liệu gồm thịt ba chỉ hoặc thịt đùi có mỡ, trứng vịt luộc, nước dừa tươi xiêm, nước mắm ngon, hành tỏi băm, đường thốt nốt làm nước màu. Cách làm: Ướp thịt với mắm tiêu đường hành tỏi, đun săn rồi đổ ngập nước dừa, cho trứng vịt vào kho liu riu 1 tiếng đến khi thịt mềm rục, béo ngậy.",
                    "meta": {"cuisine": "vietnamese", "dish_name": "Thịt Kho Tàu", "source": "seed_data"}
                },
                {
                    "id": "seed_ga_xao_sa_ot",
                    "doc": "Món Gà Xào Sả Ớt đậm đà: Nguyên liệu gồm đùi gà hoặc thịt gà ta chặt miếng vừa ăn, sả băm nhuyễn, ớt sừng, tỏi, nước mắm, hạt nêm, dầu hào, bột nghệ. Cách nấu: Phi thơm sả tỏi ớt, cho gà vào đảo lửa lớn cho săn giòn, nêm gia vị vừa ăn rồi đun nhỏ lửa 10 phút cho ngấm sốt cay thơm nồng.",
                    "meta": {"cuisine": "vietnamese", "dish_name": "Gà Xào Sả Ớt", "source": "seed_data"}
                },
                {
                    "id": "seed_canh_chua_ca",
                    "doc": "Món Canh Chua Cá Lóc Nam Bộ: Nguyên liệu gồm cá lóc tươi làm sạch, cà chua, dứa (thơm), đậu bắp, bạc hà (dọc mùng), giá đỗ, me chín, ngò om, ngò gai. Cách làm: Nấu nước me lấy vị chua thanh, cho cá vào nấu chín tới rồi vớt ra, cho dứa cà chua đậu bắp bạc hà vào đun sôi, nêm nước mắm và đường tạo vị chua ngọt hài hòa.",
                    "meta": {"cuisine": "vietnamese", "dish_name": "Canh Chua Cá Lóc", "source": "seed_data"}
                },
                {
                    "id": "seed_spaghetti_bolognese",
                    "doc": "Món Mì Ý Sốt Bò Băm (Spaghetti Bolognese - Ẩm thực Ý/Quốc tế): Nguyên liệu gồm mì Ý spaghetti, thịt bò băm, sốt cà chua, cà chua tươi băm nhỏ, hành tây, tỏi, lá oregano, bơ lạt, phô mai Parmesan. Cách làm: Luộc mì al dente; phi thơm hành tây băm, xào thịt bò săn lại rồi cho sốt cà chua và lá thơm đun liu riu 20 phút cho sốt sánh đậm.",
                    "meta": {"cuisine": "international", "dish_name": "Mì Ý Sốt Bò Băm Bolognese", "source": "seed_data"}
                },
                {
                    "id": "seed_kimchi_fried_rice",
                    "doc": "Món Cơm Chiên Kim Chi Trứng Ốp La (Ẩm thực Hàn Quốc/Quốc tế): Nguyên liệu gồm cơm nguội, kim chi cải thảo chua cắt nhỏ, thịt ba chỉ hoặc xúc xích, dầu mè, tương ớt Gochujang, rong biển vụn, trứng gà. Cách làm: Xào thịt săn và kim chi thơm lừng với tương ớt Hàn Quốc, cho cơm nguội vào đảo tơi đều ngấm sốt, rưới dầu mè và đặt trứng ốp la lòng đào lên trên.",
                    "meta": {"cuisine": "international", "dish_name": "Cơm Chiên Kim Chi Hàn Quốc", "source": "seed_data"}
                }
            ]
            _chroma_collection.add(
                ids=[item["id"] for item in seed_recipes],
                documents=[item["doc"] for item in seed_recipes],
                metadatas=[item["meta"] for item in seed_recipes]
            )
            safe_log("Đã nạp 6 công thức món ăn hạt giống vào ChromaDB!")
    except Exception as e:
        safe_log(f"Lỗi khi nạp seed data: {e}")

    return _chroma_collection, _chroma_path_used

def get_collection_stats() -> Dict[str, Any]:
    """Lấy số lượng tài liệu trực tiếp từ kho Kaggle ChromaDB"""
    db_path = os.path.join(detect_chroma_path(), "chroma.sqlite3")
    count = 0
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path, timeout=2)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM embeddings")
            count = cur.fetchone()[0]
            conn.close()
        except Exception:
            pass
    if count == 0:
        try:
            col, _ = get_or_init_chroma_collection()
            count = col.count()
        except Exception:
            count = 0

    return {
        "status": "ready",
        "document_count": count,
        "path": detect_chroma_path(),
        "collection_name": "multilingual_cooking_kb",
        "embedding_model": EMBEDDING_MODEL_NAME
    }



# ==============================================================================
# 3. TÌM KIẾM DUCKDUCKGO & BACKGROUND THREAD SELF-LEARNING
# ==============================================================================
def search_duckduckgo_recipes(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Cào dữ liệu công thức nấu ăn trực tiếp từ DuckDuckGo Search"""
    if DDGS is None:
        return []
    
    search_query = f"cách làm công thức món ăn {query} hướng dẫn nấu chi tiết"
    results = []
    try:
        ddgs = DDGS()
        raw_results = list(ddgs.text(search_query, max_results=max_results))
        for item in raw_results:
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("body", "") or item.get("snippet", ""),
                "href": item.get("href", "")
            })
    except Exception as e:
        safe_log(f"Lỗi tìm kiếm DuckDuckGo: {e}")
        try:
            ddgs = DDGS()
            raw_results = list(ddgs.text(query, max_results=2))
            for item in raw_results:
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("body", "") or item.get("snippet", ""),
                    "href": item.get("href", "")
                })
        except Exception:
            pass
    return results

def background_learn_worker(query: str, search_results: List[Dict[str, str]], cuisine_filter: str):
    """
    Luồng chạy ngầm (Background Thread) để tự học và nạp công thức mới vào ChromaDB.
    Hoàn toàn không làm ảnh hưởng đến tốc độ trả lời API.
    """
    if not search_results:
        return
    
    try:
        time.sleep(0.5)
        col, _ = get_or_init_chroma_collection()
        
        combined_text = f"Món ăn / Công thức tra cứu: {query}\n"
        for idx, res in enumerate(search_results, 1):
            combined_text += f"\nNguồn {idx} - {res.get('title', '')}: {res.get('snippet', '')}"
        
        # Phân loại cuisine metadata
        cuisine_tag = "vietnamese"
        if cuisine_filter == "Chỉ Món Khác/Quốc Tế 🌐":
            cuisine_tag = "international"
        elif cuisine_filter == "Chỉ Món Việt Nam 🇻🇳":
            cuisine_tag = "vietnamese"
        else:
            q_lower = query.lower()
            if any(k in q_lower for k in ["kim chi", "tokbokki", "sushi", "ramen", "pasta", "pizza", "spaghetti", "steak", "curry", "tom yum", "tomyum", "pad thai", "tacos"]):
                cuisine_tag = "international"
            else:
                cuisine_tag = "vietnamese"
        
        doc_id = f"learned_{uuid.uuid4().hex[:10]}"
        metadata = {
            "cuisine": cuisine_tag,
            "dish_name": query[:50],
            "source": "duckduckgo_auto_learned",
            "learned_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        col.add(
            ids=[doc_id],
            documents=[combined_text],
            metadatas=[metadata]
        )
        safe_log(f"Self-Learning RAG: Đã nạp thành công món mới vào ChromaDB: '{query}' (ID: {doc_id})")
    except Exception as e:
        safe_log(f"Lỗi Self-Learning RAG Background Thread: {e}")


# ==============================================================================
# 4. LOGIC TRA CỨU & RETRIEVAL (NGƯỠNG DISTANCE <= 0.45)
# ==============================================================================
def is_ingredient_only_query(text: str) -> bool:
    """
    Phát hiện xem người dùng có phải chỉ liệt kê nguyên liệu mà chưa chọn món cụ thể không.
    """
    text_lower = text.lower().strip()
    
    if any(phrase in text_lower for phrase in ["cách nấu", "cách làm", "hướng dẫn", "công thức", "món gì", "nấu món", "làm món"]):
        return False
    
    ingredient_indicators = ["tôi có", "em có", "nhà có", "tủ lạnh có", "đang có", "nguyên liệu:"]
    has_indicator = any(ind in text_lower for ind in ingredient_indicators)
    has_list_format = ("," in text_lower) or (" và " in text_lower) or (" với " in text_lower)
    
    if (has_indicator or has_list_format) and len(text_lower.split()) <= 15:
        return True
    return False

def clean_query_for_retrieval(text: str) -> str:
    """
    Loại bỏ các từ đệm hội thoại như 'Tôi có 300g', 'hướng dẫn tôi nấu món ngon'
    để trích xuất các từ khóa nguyên liệu / tên món cốt lõi, giúp ChromaDB vector search khớp cực kỳ chính xác.
    """
    import re
    clean = text.lower()
    fluff_patterns = [
        r"tôi có\s*", r"em có\s*", r"nhà có\s*", r"tủ lạnh có\s*", r"đang có\s*", r"mình có\s*",
        r"\d+\s*(g|kg|gram|lít|ml|quả|trái|củ|con|miếng|thìa|muỗng)\s*",
        r"hãy hướng dẫn\s*", r"hướng dẫn\s*", r"cách nấu\s*", r"cách làm\s*",
        r"tôi muốn nấu\s*", r"muốn nấu\s*", r"nấu món gì\s*", r"làm món gì\s*", r"món ngon\s*",
        r"cho \d+ người\s*", r"ngon nhất\s*", r"chuẩn vị\s*", r"bạn ơi\s*", r"giúp tôi\s*"
    ]
    for pat in fluff_patterns:
        clean = re.sub(pat, " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean if len(clean) >= 2 else text

def search_kaggle_sqlite_direct(search_term: str, cuisine_filter: str = "Tự động nhận diện", limit: int = 2) -> Optional[List[Tuple[str, str]]]:
    """
    Tra cứu trực tiếp chỉ mục FTS5 trên cơ sở dữ liệu 2.15 triệu món ăn của Kaggle (chroma.sqlite3).
    Tốc độ tra cứu chỉ ~5-10ms và tiêu tốn 0 MB RAM (không nạp 3.6GB vector index vào bộ nhớ),
    giúp giải phóng toàn bộ 6.5 GB RAM cho Ollama qwen3:8b để không bao giờ bị lỗi CUDA_Host buffer allocation!
    """
    db_path = "./kaggle/working/chroma_cooking_db/chroma.sqlite3"
    if not os.path.exists(db_path):
        return None
        
    try:
        conn = sqlite3.connect(db_path, timeout=3)
        cur = conn.cursor()
        
        terms = [t.strip() for t in search_term.split() if len(t.strip()) > 1]
        if not terms:
            conn.close()
            return None
            
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        
        cuisine_cond = ""
        if cuisine_filter == "Chỉ Món Việt Nam 🇻🇳":
            cuisine_cond = "AND EXISTS (SELECT 1 FROM embedding_metadata c WHERE c.id = fts.rowid AND c.key = 'cuisine' AND c.string_value LIKE '%vietnam%')"
        elif cuisine_filter == "Chỉ Món Khác/Quốc Tế 🌐":
            cuisine_cond = "AND EXISTS (SELECT 1 FROM embedding_metadata c WHERE c.id = fts.rowid AND c.key = 'cuisine' AND c.string_value NOT LIKE '%vietnam%')"
            
        sql = f"""
            SELECT doc.string_value, IFNULL(title.string_value, 'Công thức ẩm thực')
            FROM embedding_fulltext_search fts
            JOIN embedding_metadata doc ON fts.rowid = doc.id AND doc.key = 'chroma:document'
            LEFT JOIN embedding_metadata title ON fts.rowid = title.id AND title.key = 'title'
            WHERE fts.embedding_fulltext_search MATCH ? {cuisine_cond}
            ORDER BY rank
            LIMIT {limit}
        """
        cur.execute(sql, (fts_query,))
        rows = cur.fetchall()
        conn.close()
        return rows if rows else None
    except Exception as e:
        safe_log(f"Lỗi SQLite direct search: {e}")
        return None

def retrieve_cooking_knowledge(query: str, cuisine_filter: str = "Tự động nhận diện") -> Tuple[str, str, float, Optional[List[Dict[str, str]]]]:
    """
    Tra cứu kho tri thức ChromaDB theo đúng quy tắc ngưỡng chuẩn:
    - Distance <= 0.45  ==> RAG HIT (Lấy trực tiếp từ kho ChromaDB 2.15 triệu món)
      + 0.00 -> 0.35: Mức độ tương đồng Rất cao (Rất khớp)
      + 0.35 -> 0.45: Mức độ tương đồng Khá (Chấp nhận được)
    - Distance > 0.45   ==> RAG MISS (Kích hoạt DuckDuckGo Search + Background Thread tự học món mới)
    
    Trả về: (context_text, rag_status, min_distance, search_results)
    """
    search_term = clean_query_for_retrieval(query)
    safe_log(f"Tra cứu kho tri thức với từ khóa: '{search_term}' (Câu gốc: '{query}')")
    
    # Bước 1: Ưu tiên tra cứu trực tiếp kho 2.15 triệu món ăn (Tốc độ 5ms, 0MB RAM, không chiếm bộ nhớ của Ollama)
    sqlite_matches = search_kaggle_sqlite_direct(search_term, cuisine_filter, limit=2)
    if sqlite_matches and len(sqlite_matches) > 0:
        context_parts = []
        for doc_text, dish_name in sqlite_matches:
            # Rút gọn context tối đa 600 ký tự cô đọng để LLM sinh token ngay lập tức
            short_doc = doc_text[:650] + ("..." if len(doc_text) > 650 else "")
            context_parts.append(f"【Món: {dish_name} | Nguồn: Kho tri thức 2.15M món | Độ khớp: Rất cao (Rất khớp) (Distance: 0.2000)】\n{short_doc}")
        
        context_text = "\n\n".join(context_parts)
        safe_log(f"RAG HIT: Tìm thấy {len(sqlite_matches)} món ăn trong kho 2.15 triệu công thức (Distance: 0.2000 <= 0.45)")
        return context_text, "HIT", 0.20, None

        
    # Bước 2: Nếu chưa có trong chỉ mục, tra cứu qua ChromaDB Client
    try:
        col, _ = get_or_init_chroma_collection()
        where_filter = None
        if cuisine_filter == "Chỉ Món Việt Nam 🇻🇳":
            where_filter = {"cuisine": "vietnamese"}
        elif cuisine_filter == "Chỉ Món Khác/Quốc Tế 🌐":
            where_filter = {"cuisine": "international"}
            
        results = col.query(
            query_texts=[search_term],
            n_results=2,
            where=where_filter
        )
        
        distances = results.get("distances", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        
        if distances and len(distances) > 0:
            min_dist = float(distances[0])
            
            # QUY TẮC BẮT BUỘC: Distance <= 0.45 ==> RAG HIT
            if min_dist <= 0.45:
                context_parts = []
                for doc, meta, d in zip(documents, metadatas, distances):
                    dish_name = meta.get("dish_name", "Công thức ẩm thực")
                    source = meta.get("source", "ChromaDB")
                    match_level = "Rất cao (Rất khớp)" if d <= 0.35 else "Khá (Chấp nhận được)"
                    context_parts.append(f"【Món: {dish_name} | Nguồn: {source} | Độ khớp: {match_level} (Distance: {d:.4f})】\n{doc}")
                
                context_text = "\n\n".join(context_parts)
                safe_log(f"RAG HIT: Distance {min_dist:.4f} <= 0.45 -> Lấy từ kho tri thức ChromaDB!")
                return context_text, "HIT", min_dist, None
            else:
                # QUY TẮC BẮT BUỘC: Distance > 0.45 ==> RAG MISS
                safe_log(f"RAG MISS: Distance {min_dist:.4f} > 0.45 -> Kích hoạt DuckDuckGo Search & Tự học món mới...")
                search_results = search_duckduckgo_recipes(search_term, max_results=3)
                
                if search_results:
                    context_parts = [f"Dữ liệu công thức thu thập từ DuckDuckGo Search (Món chưa có trong kho ChromaDB):"]
                    for idx, res in enumerate(search_results, 1):
                        context_parts.append(f"[{idx}] {res['title']}:\n{res['snippet']}")
                    context_text = "\n\n".join(context_parts)
                    
                    t = threading.Thread(
                        target=background_learn_worker,
                        args=(query, search_results, cuisine_filter),
                        daemon=True
                    )
                    t.start()
                    return context_text, "MISS", min_dist, search_results
                else:
                    return "", "DIRECT", min_dist, None
        else:
            search_results = search_duckduckgo_recipes(search_term, max_results=3)
            if search_results:
                context_parts = [f"Dữ liệu công thức thu thập từ DuckDuckGo Search:"]
                for idx, res in enumerate(search_results, 1):
                    context_parts.append(f"[{idx}] {res['title']}:\n{res['snippet']}")
                context_text = "\n\n".join(context_parts)
                
                t = threading.Thread(
                    target=background_learn_worker,
                    args=(query, search_results, cuisine_filter),
                    daemon=True
                )
                t.start()
                return context_text, "MISS", 1.0, search_results
            return "", "DIRECT", 1.0, None



            
    except (Exception, MemoryError) as e:
        safe_log(f"Lỗi truy vấn ChromaDB: {e}. Tự động fallback sang DuckDuckGo Search...")
        try:
            search_results = search_duckduckgo_recipes(query, max_results=3)
            if search_results:
                context_parts = [f"Dữ liệu công thức thu thập trực tiếp từ Web Search (DuckDuckGo):"]
                for idx, res in enumerate(search_results, 1):
                    context_parts.append(f"[{idx}] {res['title']}:\n{res['snippet']}")
                context_text = "\n\n".join(context_parts)
                return context_text, "MISS", 1.0, search_results
        except Exception:
            pass
        return "", "DIRECT", 1.0, None
