(function () {
  const messagesEl = document.getElementById("messages");
  const inputEl = document.getElementById("input");
  const sendBtn = document.getElementById("send");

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

  function scrollBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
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

  async function send() {
    const text = inputEl.value.trim();
    if (!text) return;
    removeEmptyHint();
    appendUser(text);
    inputEl.value = "";
    inputEl.style.height = "auto";
    sendBtn.disabled = true;
    showTyping();
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: text }),
      });
      hideTyping();
      const raw = await res.text();
      let data;
      try {
        data = JSON.parse(raw);
      } catch (_) {
        throw new Error(raw || "响应无效");
      }
      if (!res.ok) {
        throw new Error(data.detail || data.error || "请求失败");
      }
      appendAssistant(formatOutcome(data));
    } catch (e) {
      hideTyping();
      appendAssistant(
        '<div class="bubble error">出错了：' +
          escapeHtml(e.message || String(e)) +
          '</div><div class="meta">助手</div>'
      );
    } finally {
      sendBtn.disabled = false;
      inputEl.focus();
    }
  }

  showEmptyHint();

  sendBtn.addEventListener("click", send);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });
  inputEl.addEventListener("input", () => {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + "px";
  });
  inputEl.focus();
})();
