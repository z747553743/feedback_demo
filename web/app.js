(function () {
  const STORAGE_KEY = "feedback_user_id";

  const messagesEl = document.getElementById("messages");
  const inputEl = document.getElementById("input");
  const sendBtn = document.getElementById("send");
  const userIdEl = document.getElementById("userId");
  const randomUserBtn = document.getElementById("randomUserId");

  let ws = null;
  /** @type {boolean} */
  let sessionReady = false;

  function getOrCreateUserId() {
    let id = localStorage.getItem(STORAGE_KEY);
    if (!id || !String(id).trim()) {
      id = "user-" + Math.random().toString(36).slice(2, 14);
      localStorage.setItem(STORAGE_KEY, id);
    }
    return String(id).trim();
  }

  userIdEl.value = getOrCreateUserId();

  function newRandomUserId() {
    return "user-" + Math.random().toString(36).slice(2, 14);
  }

  function typeLabel(t) {
    const map = {
      consultation: "咨询",
      bug: "Bug",
      feature: "需求",
      unknown: "未分类",
    };
    return map[t] || t;
  }

  function appendUser(text) {
    const row = document.createElement("div");
    row.className = "row user";
    row.innerHTML = '<div class="bubble"></div><div class="meta">我</div>';
    row.querySelector(".bubble").textContent = text;
    messagesEl.appendChild(row);
    scrollBottom();
  }

  function appendAssistant(html) {
    const row = document.createElement("div");
    row.className = "row assistant";
    row.innerHTML = html;
    messagesEl.appendChild(row);
    scrollBottom();
  }

  function showTyping() {
    const row = document.createElement("div");
    row.className = "row assistant";
    row.id = "typing-row";
    row.innerHTML =
      '<div class="bubble"><span class="typing"><span></span><span></span><span></span></span></div>';
    messagesEl.appendChild(row);
    scrollBottom();
  }

  function hideTyping() {
    document.getElementById("typing-row")?.remove();
  }

  function formatOutcome(data) {
    const t = typeLabel(data.feedback_type);
    let body = '<span class="tag">' + t + "</span>";
    body += '<div class="bubble">【' + t + "】" + escapeHtml(data.reason || "");
    if (data.consultation_reply && data.consultation_reply.message) {
      body += "\n\n" + escapeHtml(data.consultation_reply.message);
    }
    if (data.bug_record) {
      const b = data.bug_record;
      body +=
        "\n\n已记录 Bug：" +
        escapeHtml(b.title || "") +
        "\n" +
        escapeHtml(b.detail || "");
    }
    if (data.feature_doc) {
      const d = data.feature_doc;
      body +=
        "\n\n已生成需求文档：" +
        escapeHtml(d.output_path || "") +
        "\n标题：" +
        escapeHtml(d.title || "");
    }
    body += '</div><div class="meta">助手</div>';
    return body;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showEmptyHint() {
    if (messagesEl.children.length) return;
    const div = document.createElement("div");
    div.className = "empty";
    div.id = "empty-hint";
    div.innerHTML =
      '<div class="empty-icon" aria-hidden="true">' +
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>' +
      "</div>" +
      "<span>在下方输入内容，开始你的第一条反馈</span>";
    messagesEl.appendChild(div);
  }

  function removeEmptyHint() {
    document.getElementById("empty-hint")?.remove();
  }

  function clearMessages() {
    messagesEl.innerHTML = "";
  }

  function scrollBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function wsUrl() {
    const p = location.protocol === "https:" ? "wss:" : "ws:";
    return p + "//" + location.host + "/ws";
  }

  function setComposerEnabled(on) {
    inputEl.disabled = !on;
    sendBtn.disabled = !on;
  }

  function persistUserId() {
    const uid = userIdEl.value.trim() || "h5-user";
    userIdEl.value = uid;
    localStorage.setItem(STORAGE_KEY, uid);
    return uid;
  }

  function handleIncoming(raw) {
    let data;
    try {
      data = JSON.parse(raw);
    } catch (_) {
      hideTyping();
      appendAssistant(
        '<div class="bubble error">响应格式无效</div><div class="meta">助手</div>'
      );
      setComposerEnabled(true);
      return;
    }

    if (data.type === "history") {
      clearMessages();
      sessionReady = true;
      setComposerEnabled(true);
      const turns = data.turns || [];
      if (turns.length === 0) {
        showEmptyHint();
      } else {
        removeEmptyHint();
        for (const t of turns) {
          if (t.user_content) {
            appendUser(t.user_content);
          }
          if (t.outcome) {
            appendAssistant(formatOutcome(t.outcome));
          }
        }
      }
      return;
    }

    if (data.type === "outcome") {
      hideTyping();
      appendAssistant(formatOutcome(data.outcome));
      setComposerEnabled(true);
      inputEl.focus();
      return;
    }

    if (data.type === "error") {
      hideTyping();
      appendAssistant(
        '<div class="bubble error">' +
          escapeHtml(data.message || "错误") +
          '</div><div class="meta">助手</div>'
      );
      setComposerEnabled(true);
      inputEl.focus();
    }
  }

  function connectWs() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      return;
    }
    sessionReady = false;
    setComposerEnabled(false);

    try {
      ws = new WebSocket(wsUrl());
    } catch (e) {
      appendAssistant(
        '<div class="bubble error">无法创建连接：' +
          escapeHtml(e.message || String(e)) +
          '</div><div class="meta">助手</div>'
      );
      setComposerEnabled(true);
      return;
    }

    ws.onopen = function () {
      persistUserId();
      ws.send(
        JSON.stringify({
          type: "init",
          user_id: userIdEl.value.trim() || "h5-user",
        })
      );
    };

    ws.onmessage = function (ev) {
      handleIncoming(ev.data);
    };

    ws.onerror = function () {};

    ws.onclose = function () {
      const hadSession = sessionReady;
      ws = null;
      sessionReady = false;
      if (!hadSession) {
        hideTyping();
        clearMessages();
        appendAssistant(
          '<div class="bubble error">无法连接服务器，请确认本页地址可访问且服务已启动</div><div class="meta">助手</div>'
        );
        showEmptyHint();
      } else {
        hideTyping();
        appendAssistant(
          '<div class="bubble error">连接已断开，请刷新页面后继续使用</div><div class="meta">助手</div>'
        );
      }
      setComposerEnabled(true);
    };
  }

  function reconnectForUserChange() {
    persistUserId();
    if (ws) {
      try {
        ws.close();
      } catch (_) {}
      ws = null;
    }
    clearMessages();
    showEmptyHint();
    connectWs();
  }

  function send() {
    const text = inputEl.value.trim();
    if (!text) return;
    if (!sessionReady || !ws || ws.readyState !== WebSocket.OPEN) {
      appendAssistant(
        '<div class="bubble error">请等待会话加载完成后再发送</div><div class="meta">助手</div>'
      );
      return;
    }

    removeEmptyHint();
    appendUser(text);
    inputEl.value = "";
    inputEl.style.height = "auto";
    setComposerEnabled(false);
    showTyping();
    try {
      ws.send(JSON.stringify({ type: "message", content: text }));
    } catch (e) {
      hideTyping();
      appendAssistant(
        '<div class="bubble error">' +
          escapeHtml(e.message || String(e)) +
          '</div><div class="meta">助手</div>'
      );
      setComposerEnabled(true);
    }
  }

  userIdEl.addEventListener("change", function () {
    reconnectForUserChange();
  });

  randomUserBtn.addEventListener("click", function () {
    userIdEl.value = newRandomUserId();
    reconnectForUserChange();
  });

  sendBtn.addEventListener("click", send);
  inputEl.addEventListener("input", function () {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + "px";
  });

  showEmptyHint();
  connectWs();
  inputEl.focus();
})();
