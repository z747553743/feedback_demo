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
  /** @type {string|null} */
  let inFlightRequestId = null;
  /** @type {string|null} */
  let inFlightContent = null;
  let reconnectTimer = null;
  let reconnectAttempt = 0;
  const reconnectMaxMs = 30000;
  /** @type {ReturnType<typeof setInterval>|null} */
  let heartbeatTimer = null;
  const HEARTBEAT_MS = 10000;
  /** @type {boolean} */
  let suppressReconnect = false;
  /** @type {boolean} */
  let initialConnectTouched = false;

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
    // Bug 分流：用户侧只展示 BugAnalyzer 生成的 detail（与 _user_ack_detail 一致），
    // 不把分类器 reason（内部判定说明/复述）与 detail 拼在一起。
    if (data.bug_record) {
      const b = data.bug_record;
      body +=
        '<div class="bubble">' +
        escapeHtml(b.detail || data.reason || "") +
        "</div><div class=\"meta\">助手</div>";
      return body;
    }
    if (data.feature_doc) {
      const d = data.feature_doc;
      body +=
        '<div class="bubble">' +
        escapeHtml(
          d.message ||
            "您说的功能《新产品功能需求》已记录到系统，我们会尽快提上日程，敬请期待！"
        ) +
        "</div><div class=\"meta\">助手</div>";
      return body;
    }
    body += '<div class="bubble">【' + t + "】" + escapeHtml(data.reason || "");
    if (data.consultation_reply && data.consultation_reply.message) {
      body += "\n\n" + escapeHtml(data.consultation_reply.message);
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

  function clearReconnectTimer() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  }

  function clearHeartbeat() {
    if (heartbeatTimer) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }
  }

  function startHeartbeat() {
    clearHeartbeat();
    heartbeatTimer = setInterval(function () {
      if (ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: "ping", t: Date.now() }));
        } catch (_) {}
      }
    }, HEARTBEAT_MS);
  }

  function scheduleReconnect() {
    clearReconnectTimer();
    const base = Math.min(
      reconnectMaxMs,
      1000 * Math.pow(2, Math.min(reconnectAttempt, 5))
    );
    const jitter = Math.random() * 400;
    const delay = base + jitter;
    reconnectAttempt += 1;
    reconnectTimer = setTimeout(function () {
      reconnectTimer = null;
      connectWs();
    }, delay);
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

    if (data.type === "pong") {
      return;
    }

    if (data.type === "history") {
      clearMessages();
      sessionReady = true;
      reconnectAttempt = 0;
      clearReconnectTimer();
      setComposerEnabled(true);
      const turns = data.turns || [];
      const inflight = data.inflight || null;
      const clientPending =
        inFlightRequestId !== null && inFlightContent !== null;
      if (turns.length === 0 && !inflight && !clientPending) {
        showEmptyHint();
        inFlightRequestId = null;
        inFlightContent = null;
        hideTyping();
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
        if (inflight && inflight.content) {
          appendUser(String(inflight.content));
          showTyping();
          inFlightRequestId = inflight.request_id || "pending";
          inFlightContent = String(inflight.content);
        } else if (
          clientPending &&
          turns.length &&
          turns[turns.length - 1].user_content === inFlightContent &&
          turns[turns.length - 1].outcome
        ) {
          inFlightRequestId = null;
          inFlightContent = null;
          hideTyping();
        } else if (clientPending) {
          appendUser(inFlightContent);
          hideTyping();
          appendAssistant(
            '<div class="bubble error">连接曾中断，上一条可能未送达，请重新发送。</div><div class="meta">助手</div>'
          );
          inFlightRequestId = null;
          inFlightContent = null;
        } else {
          inFlightRequestId = null;
          inFlightContent = null;
          hideTyping();
        }
      }
      return;
    }

    if (data.type === "accepted") {
      inFlightRequestId = data.request_id || inFlightRequestId;
      if (data.content) {
        inFlightContent = String(data.content);
      }
      return;
    }

    if (data.type === "outcome") {
      const oc = data.outcome || {};
      if (oc.routing_only) {
        hideTyping();
        appendAssistant(formatOutcome(oc));
        showTyping();
        setComposerEnabled(false);
        return;
      }
      hideTyping();
      inFlightRequestId = null;
      inFlightContent = null;
      appendAssistant(formatOutcome(oc));
      setComposerEnabled(true);
      inputEl.focus();
      return;
    }

    if (data.type === "error") {
      hideTyping();
      inFlightRequestId = null;
      inFlightContent = null;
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
    suppressReconnect = false;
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
      scheduleReconnect();
      return;
    }

    ws.onopen = function () {
      reconnectAttempt = 0;
      clearReconnectTimer();
      startHeartbeat();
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

    ws.onclose = function (ev) {
      if (ev.target !== ws) {
        return;
      }
      clearHeartbeat();
      if (suppressReconnect) {
        suppressReconnect = false;
        ws = null;
        sessionReady = false;
        inFlightRequestId = null;
        inFlightContent = null;
        hideTyping();
        return;
      }
      const hadSession = sessionReady;
      const waitOutcome = inFlightRequestId !== null;
      ws = null;
      sessionReady = false;
      if (!hadSession) {
        hideTyping();
        inFlightRequestId = null;
        inFlightContent = null;
        if (!initialConnectTouched) {
          initialConnectTouched = true;
          clearMessages();
          appendAssistant(
            '<div class="bubble error">无法连接服务器，将自动重试。请确认服务已启动。</div><div class="meta">助手</div>'
          );
          showEmptyHint();
        }
        setComposerEnabled(false);
        scheduleReconnect();
        return;
      }
      if (!waitOutcome) {
        hideTyping();
        inFlightRequestId = null;
        inFlightContent = null;
      }
      setComposerEnabled(false);
      scheduleReconnect();
    };
  }

  function reconnectForUserChange() {
    persistUserId();
    suppressReconnect = true;
    clearReconnectTimer();
    reconnectAttempt = 0;
    inFlightRequestId = null;
    inFlightContent = null;
    initialConnectTouched = false;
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
    inFlightRequestId = "pending";
    inFlightContent = text;
    showTyping();
    try {
      ws.send(JSON.stringify({ type: "message", content: text }));
    } catch (e) {
      hideTyping();
      inFlightRequestId = null;
      inFlightContent = null;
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
