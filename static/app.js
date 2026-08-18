/**
 * ==============================================================================
 * BẾP TRƯỞNG AI - JAVASCRIPT FRONTEND CONTROLLER (SSE STREAMING & STATE MANAGEMENT)
 * ==============================================================================
 */

// State toàn cục
let activeSessionId = null;
let currentAbortController = null;
let isGenerating = false;
let sessionToRename = null;

// DOM Elements
const chatFeed = document.getElementById("chat-feed");
const chatInput = document.getElementById("chat-input");
const btnSend = document.getElementById("btn-send");
const btnNewChat = document.getElementById("btn-new-chat");
const sessionsList = document.getElementById("sessions-list");
const cuisineFilter = document.getElementById("cuisine-filter");
const modelSelect = document.getElementById("model-select");
const stopContainer = document.getElementById("stop-generating-container");
const btnStop = document.getElementById("btn-stop-generating");
const activeSessionTitle = document.getElementById("active-session-title");
const activeCuisineBadge = document.getElementById("active-cuisine-badge");
const chromaDocCount = document.getElementById("chroma-doc-count");
const chromaPath = document.getElementById("chroma-path");
const renameModal = document.getElementById("rename-modal");
const renameInput = document.getElementById("rename-input");
const btnModalCancel = document.getElementById("btn-modal-cancel");
const btnModalSave = document.getElementById("btn-modal-save");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebar-toggle");
const btnScrollBottom = document.getElementById("btn-scroll-bottom");

// Cấu hình marked.js cho Markdown
if (window.marked) {
    marked.setOptions({
        breaks: true,
        gfm: true
    });
}

// ==============================================================================
// 1. KHỞI TẠO ỨNG DỤNG (INITIALIZATION)
// ==============================================================================
document.addEventListener("DOMContentLoaded", async () => {
    setupEventListeners();
    await fetchModels();
    await fetchChromaStatus();
    await loadSessions();
});

function setupEventListeners() {
    // Gửi tin nhắn
    btnSend.addEventListener("click", handleSendMessage);
    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    });

    // Auto resize chat input
    chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = Math.min(chatInput.scrollHeight, 150) + "px";
    });

    // Tạo đoạn chat mới
    btnNewChat.addEventListener("click", async () => {
        await createNewSession();
    });

    // Thay đổi bộ lọc ẩm thực
    cuisineFilter.addEventListener("change", async () => {
        if (activeSessionId) {
            activeCuisineBadge.textContent = "🍲 Phong cách: " + cuisineFilter.value;
            await fetch(`/api/sessions/${activeSessionId}`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ cuisine_filter: cuisineFilter.value })
            });
        }
    });

    // Nút dừng tạo câu trả lời
    btnStop.addEventListener("click", handleStopGenerating);

    // Modal đổi tên
    btnModalCancel.addEventListener("click", () => {
        renameModal.style.display = "none";
        sessionToRename = null;
    });

    btnModalSave.addEventListener("click", handleSaveRename);
    renameInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") handleSaveRename();
    });

    // Toggle Sidebar trên mobile
    if (sidebarToggle) {
        sidebarToggle.addEventListener("click", () => {
            sidebar.classList.toggle("open");
        });
    }
}


// ==============================================================================
// 2. REST API CALLS (MODELS, STATUS, SESSIONS)
// ==============================================================================
async function fetchModels() {
    try {
        const res = await fetch("/api/models");
        const data = await res.json();
        if (data.models && data.models.length > 0) {
            let preferredModel = data.models[0];
            for (const m of data.models) {
                if (m.includes("qwen3") || m.includes("qwen2.5")) {
                    preferredModel = m;
                    break;
                }
            }
            if (modelSelect) {
                modelSelect.value = preferredModel;
            }
        }
    } catch (e) {
        console.error("Lỗi lấy danh sách models:", e);
    }
}

async function fetchChromaStatus() {
    try {
        const res = await fetch("/api/status");
        const data = await res.json();
        if (data.chromadb && chromaDocCount) {
            const count = data.chromadb.document_count || 0;
            chromaDocCount.textContent = `${count.toLocaleString("vi-VN")} món`;
        }
    } catch (e) {
        console.error("Lỗi lấy status Chroma:", e);
    }
}


async function loadSessions() {
    try {
        const res = await fetch("/api/sessions");
        const data = await res.json();
        const sessions = data.sessions || [];

        if (sessions.length === 0) {
            await createNewSession();
        } else {
            renderSessionsList(sessions);
            // Chọn session đầu tiên nếu chưa có activeSessionId
            if (!activeSessionId || !sessions.find(s => s.session_id === activeSessionId)) {
                await selectSession(sessions[0].session_id);
            }
        }
    } catch (e) {
        console.error("Lỗi tải danh sách sessions:", e);
    }
}

async function createNewSession(title = "Đoạn chat mới") {
    try {
        const res = await fetch("/api/sessions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                title: title,
                cuisine_filter: cuisineFilter.value
            })
        });
        const data = await res.json();
        if (data.session) {
            await loadSessions();
            await selectSession(data.session.session_id);
        }
    } catch (e) {
        console.error("Lỗi tạo session mới:", e);
    }
}

function renderSessionsList(sessions) {
    sessionsList.innerHTML = "";
    sessions.forEach(sess => {
        const isActive = sess.session_id === activeSessionId;
        const item = document.createElement("div");
        item.className = `session-item ${isActive ? "active" : ""}`;
        item.innerHTML = `
            <div class="session-title-wrapper" onclick="selectSession('${sess.session_id}')">
                <i class="fa-regular fa-comment-dots"></i>
                <span class="session-title">${escapeHtml(sess.title)}</span>
            </div>
            <div class="session-actions">
                <button class="btn-icon-action" title="Đổi tên" onclick="openRenameModal('${sess.session_id}', '${escapeHtml(sess.title)}')">
                    <i class="fa-solid fa-pen"></i>
                </button>
                <button class="btn-icon-action delete" title="Xóa" onclick="deleteSession('${sess.session_id}')">
                    <i class="fa-solid fa-trash"></i>
                </button>
            </div>
        `;
        sessionsList.appendChild(item);
    });
}

async function selectSession(sessionId) {
    if (isGenerating) {
        alert("Vui lòng đợi Bếp Trưởng phản hồi xong hoặc bấm 'Dừng tạo' trước khi chuyển phiên.");
        return;
    }

    activeSessionId = sessionId;
    
    // Cập nhật giao diện danh sách
    const items = document.querySelectorAll(".session-item");
    items.forEach(el => el.classList.remove("active"));
    
    // Tải thông tin và tin nhắn của session
    try {
        const res = await fetch(`/api/sessions/${sessionId}/messages`);
        const data = await res.json();
        const messages = data.messages || [];

        // Tìm metadata của session
        const sessRes = await fetch("/api/sessions");
        const sessData = await sessRes.json();
        const currentSess = (sessData.sessions || []).find(s => s.session_id === sessionId);

        if (currentSess) {
            activeSessionTitle.textContent = currentSess.title;
            if (currentSess.cuisine_filter) {
                cuisineFilter.value = currentSess.cuisine_filter;
                activeCuisineBadge.textContent = "🍲 Phong cách: " + currentSess.cuisine_filter;
            }
        }

        renderMessages(messages);
        renderSessionsList(sessData.sessions || []);

        // Đóng sidebar trên mobile
        if (sidebar) sidebar.classList.remove("open");
    } catch (e) {
        console.error("Lỗi nạp tin nhắn session:", e);
    }
}

function openRenameModal(sessionId, currentTitle) {
    sessionToRename = sessionId;
    renameInput.value = currentTitle;
    renameModal.style.display = "flex";
    renameInput.focus();
}

async function handleSaveRename() {
    if (!sessionToRename) return;
    const newTitle = renameInput.value.trim();
    if (!newTitle) return;

    try {
        await fetch(`/api/sessions/${sessionToRename}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: newTitle })
        });
        renameModal.style.display = "none";
        sessionToRename = null;
        await loadSessions();
        if (activeSessionId) {
            const sessRes = await fetch("/api/sessions");
            const sessData = await sessRes.json();
            const s = (sessData.sessions || []).find(x => x.session_id === activeSessionId);
            if (s) activeSessionTitle.textContent = s.title;
        }
    } catch (e) {
        console.error("Lỗi đổi tên session:", e);
    }
}

async function deleteSession(sessionId) {
    if (!confirm("Bạn có chắc chắn muốn xóa đoạn chat này không?")) return;
    try {
        await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
        if (activeSessionId === sessionId) {
            activeSessionId = null;
        }
        await loadSessions();
    } catch (e) {
        console.error("Lỗi xóa session:", e);
    }
}


// ==============================================================================
// 3. RENDER TIN NHẮN (MESSAGE FEED)
// ==============================================================================
function renderMessages(messages) {
    chatFeed.innerHTML = "";

    if (!messages || messages.length === 0) {
        renderWelcomeScreen();
        return;
    }

    messages.forEach(msg => {
        appendMessageBubble(msg.role, msg.content, msg.date);
    });

    scrollToBottom();
}

function renderWelcomeScreen() {
    chatFeed.innerHTML = `
        <div class="welcome-container" id="welcome-screen">
            <div class="welcome-avatar">👨‍🍳</div>
            <h2>Chào mừng bạn đến với Bếp Trưởng AI!</h2>
            <p>Hãy liệt kê nguyên liệu bạn đang có trong tủ lạnh hoặc yêu cầu một món ăn bất kỳ. Tôi sẽ tư vấn công thức nấu nướng chuẩn vị 5 phần chi tiết nhất!</p>
            
            <div class="quick-prompts-grid">
                <div class="quick-prompt-card" onclick="sendQuickPrompt('Tủ lạnh tôi có 300g thịt gà và nấm hương')">
                    <span class="prompt-icon">🍗</span>
                    <div class="prompt-content">
                        <strong>Thịt gà & Nấm hương</strong>
                        <p>Gợi ý món xào sả ớt hoặc hầm nấm...</p>
                    </div>
                </div>
                <div class="quick-prompt-card" onclick="sendQuickPrompt('Hướng dẫn cách nấu Phở Bò Hà Nội chuẩn vị truyền thống')">
                    <span class="prompt-icon">🍜</span>
                    <div class="prompt-content">
                        <strong>Phở Bò Hà Nội</strong>
                        <p>Bí quyết ninh nước dùng trong & thơm...</p>
                    </div>
                </div>
                <div class="quick-prompt-card" onclick="sendQuickPrompt('Tôi muốn nấu Mì Ý sốt bò băm Spaghetti Bolognese cho 2 người')">
                    <span class="prompt-icon">🍝</span>
                    <div class="prompt-content">
                        <strong>Mì Ý Spaghetti</strong>
                        <p>Sốt bò băm cà chua đậm đà chuẩn Âu...</p>
                    </div>
                </div>
            </div>
        </div>
    `;
}

function appendMessageBubble(role, content, timestamp = null, meta = null) {
    // Xóa welcome screen nếu đang có
    const welcome = document.getElementById("welcome-screen");
    if (welcome) welcome.remove();

    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.innerHTML = role === "user" ? "👤" : "👨‍🍳";

    const wrapper = document.createElement("div");
    wrapper.className = "message-bubble-wrapper";

    // Badge RAG nếu có
    if (meta && role === "assistant") {
        const badgeContainer = document.createElement("div");
        badgeContainer.className = "rag-badge-container";
        
        let badgeClass = "rag-direct";
        let badgeText = "💬 Phản hồi trực tiếp từ Bếp Trưởng";

        if (meta.rag_status === "HIT") {
            badgeClass = "rag-hit";
            badgeText = `⚡ Kho Tri Thức ChromaDB (Khớp: ${(1 - meta.distance_score).toFixed(2)})`;
        } else if (meta.rag_status === "MISS") {
            badgeClass = "rag-miss";
            badgeText = `🌐 Web Search DuckDuckGo (Dist: ${meta.distance_score.toFixed(3)})`;
        }

        badgeContainer.innerHTML = `<span class="rag-badge ${badgeClass}">${badgeText}</span>`;
        wrapper.appendChild(badgeContainer);
    }

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    
    if (role === "assistant" && window.marked) {
        bubble.innerHTML = marked.parse(content || "");
    } else {
        bubble.textContent = content;
    }

    wrapper.appendChild(bubble);

    if (timestamp) {
        const timeEl = document.createElement("div");
        timeEl.className = "message-time";
        timeEl.textContent = timestamp;
        wrapper.appendChild(timeEl);
    }

    row.appendChild(avatar);
    row.appendChild(wrapper);
    chatFeed.appendChild(row);

    return { row, bubble, wrapper };
}

let isAutoScrollEnabled = true;

// Hàm kiểm tra xem thanh cuộn có đang ở sát đáy không (khoảng cách <= 40px)
function isNearBottom() {
    return (chatFeed.scrollHeight - chatFeed.scrollTop - chatFeed.clientHeight) <= 40;
}

// Bắt sự kiện người dùng chủ động lăn chuột hoặc vuốt để lướt lên
chatFeed.addEventListener("wheel", (e) => {
    if (e.deltaY < 0) {
        // Người dùng đang lăn chuột LÊN
        isAutoScrollEnabled = false;
        if (btnScrollBottom && isGenerating) btnScrollBottom.style.display = "flex";
    } else if (isNearBottom()) {
        // Người dùng đã lăn chuột XUỐNG sát đáy
        isAutoScrollEnabled = true;
        if (btnScrollBottom) btnScrollBottom.style.display = "none";
    }
}, { passive: true });

chatFeed.addEventListener("touchmove", () => {
    if (!isNearBottom()) {
        isAutoScrollEnabled = false;
        if (btnScrollBottom && isGenerating) btnScrollBottom.style.display = "flex";
    } else {
        isAutoScrollEnabled = true;
        if (btnScrollBottom) btnScrollBottom.style.display = "none";
    }
}, { passive: true });

chatFeed.addEventListener("scroll", () => {
    if (isNearBottom()) {
        isAutoScrollEnabled = true;
        if (btnScrollBottom) btnScrollBottom.style.display = "none";
    }
}, { passive: true });

if (btnScrollBottom) {
    btnScrollBottom.addEventListener("click", () => {
        isAutoScrollEnabled = true;
        btnScrollBottom.style.display = "none";
        scrollToBottom(true);
    });
}

function scrollToBottom(force = false) {
    if (force || isAutoScrollEnabled) {
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }
}

function sendQuickPrompt(promptText) {
    chatInput.value = promptText;
    handleSendMessage();
}


// ==============================================================================
// 4. SSE STREAMING CHAT PIPELINE & STOP GENERATING
// ==============================================================================
async function handleSendMessage() {
    const text = chatInput.value.trim();
    if (!text || isGenerating || !activeSessionId) return;

    chatInput.value = "";
    chatInput.style.height = "auto";
    chatInput.disabled = true;
    btnSend.disabled = true;

    // Reset về chế độ bám sát đáy khi user vừa gửi tin nhắn mới
    isAutoScrollEnabled = true;
    if (btnScrollBottom) btnScrollBottom.style.display = "none";

    // 1. Thêm tin nhắn user vào UI ngay lập tức
    appendMessageBubble("user", text, new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" }));
    scrollToBottom(true);

    // 2. Tạo khung phản hồi của Assistant
    const { bubble, wrapper } = appendMessageBubble("assistant", "");
    bubble.innerHTML = '<span style="color: var(--text-dim);">👨‍🍳 Bếp Trưởng đang chuẩn bị công thức...</span>';
    scrollToBottom(true);

    isGenerating = true;
    stopContainer.style.display = "flex";
    currentAbortController = new AbortController();

    let assistantFullText = "";
    let badgeAdded = false;
    let renderScheduled = false;

    function scheduleRender() {
        if (!renderScheduled) {
            renderScheduled = true;
            requestAnimationFrame(() => {
                if (window.marked) {
                    bubble.innerHTML = marked.parse(assistantFullText);
                } else {
                    bubble.textContent = assistantFullText;
                }
                
                // CHỈ CUỘN NẾU NGƯỜI DÙNG KHÔNG CHỦ ĐỘNG LƯỚT LÊN XEM TIN CŨ
                if (isAutoScrollEnabled) {
                    chatFeed.scrollTop = chatFeed.scrollHeight;
                } else if (btnScrollBottom && isGenerating) {
                    btnScrollBottom.style.display = "flex";
                }
                
                renderScheduled = false;
            });
        }
    }

    try {
        const response = await fetch("/api/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: activeSessionId,
                message: text,
                cuisine_filter: cuisineFilter.value,
                model: modelSelect ? modelSelect.value : "qwen3:8b"
            }),
            signal: currentAbortController.signal
        });

        if (!response.ok) {
            throw new Error(`HTTP error ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n\n");
            buffer = lines.pop();

            for (const line of lines) {
                if (line.startsWith("data: ")) {
                    const jsonStr = line.replace("data: ", "").trim();
                    if (!jsonStr) continue;

                    try {
                        const eventData = JSON.parse(jsonStr);

                        if (eventData.event === "meta") {
                            if (!badgeAdded) {
                                const badgeContainer = document.createElement("div");
                                badgeContainer.className = "rag-badge-container";
                                
                                let badgeClass = "rag-direct";
                                let badgeText = "💬 Phản hồi trực tiếp từ Bếp Trưởng";

                                if (eventData.rag_status === "HIT") {
                                    badgeClass = "rag-hit";
                                    badgeText = `⚡ Kho Tri Thức ChromaDB (Khớp: ${(1 - eventData.distance_score).toFixed(2)})`;
                                } else if (eventData.rag_status === "MISS") {
                                    badgeClass = "rag-miss";
                                    badgeText = `🌐 Web Search DuckDuckGo (Dist: ${eventData.distance_score.toFixed(3)})`;
                                }

                                badgeContainer.innerHTML = `<span class="rag-badge ${badgeClass}">${badgeText}</span>`;
                                wrapper.insertBefore(badgeContainer, bubble);
                                badgeAdded = true;
                            }
                        } else if (eventData.event === "token") {
                            assistantFullText += eventData.token;
                            scheduleRender();
                        } else if (eventData.event === "status") {
                            bubble.innerHTML = `<span style="color: var(--primary); font-size: 0.88rem;">${escapeHtml(eventData.message)}</span>`;
                        } else if (eventData.event === "error") {
                            bubble.innerHTML += `<div style="color: var(--danger); margin-top: 8px;">${escapeHtml(eventData.error)}</div>`;
                        } else if (eventData.event === "done") {
                            // Render bản Markdown cuối cùng chuẩn xác nhất
                            if (window.marked) {
                                bubble.innerHTML = marked.parse(assistantFullText);
                            }
                            if (isAutoScrollEnabled) {
                                chatFeed.scrollTop = chatFeed.scrollHeight;
                            }
                        }
                    } catch (err) {
                        console.error("Lỗi parse SSE JSON:", err, jsonStr);
                    }
                }
            }
        }
        
        // Render chốt khi hoàn tất
        if (window.marked) {
            bubble.innerHTML = marked.parse(assistantFullText);
        }
        if (isAutoScrollEnabled) {
            chatFeed.scrollTop = chatFeed.scrollHeight;
        }

    } catch (err) {
        if (err.name !== "AbortError") {
            bubble.innerHTML += `<div style="color: var(--danger); margin-top: 8px;">⚠️ Lỗi kết nối: ${escapeHtml(err.message)}</div>`;
        }
    } finally {
        isGenerating = false;
        stopContainer.style.display = "none";
        if (btnScrollBottom) btnScrollBottom.style.display = "none";
        chatInput.disabled = false;
        btnSend.disabled = false;
        chatInput.focus();
        currentAbortController = null;



        // Cập nhật lại danh sách sessions để hiển thị tiêu đề tự động
        await fetchChromaStatus();
        await loadSessions();
    }
}

async function handleStopGenerating() {
    if (!isGenerating || !activeSessionId) return;

    try {
        await fetch("/api/chat/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: activeSessionId })
        });
    } catch (e) {
        console.error("Lỗi gửi tín hiệu stop:", e);
    }

    if (currentAbortController) {
        currentAbortController.abort();
    }
}

function escapeHtml(str) {
    if (!str) return "";
    return str.replace(/&/g, "&amp;")
              .replace(/</g, "&lt;")
              .replace(/>/g, "&gt;")
              .replace(/"/g, "&quot;")
              .replace(/'/g, "&#039;");
}
