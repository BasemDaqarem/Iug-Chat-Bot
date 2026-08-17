/* ============================================================
   المساعد الجامعي — chat page logic
   ============================================================ */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);

  // ---------- auth guard ----------
  let auth;
  try { auth = JSON.parse(sessionStorage.getItem("iug_auth") || "null"); } catch (_) {}
  if (!auth || (!auth.token && auth.role !== "guest")) {
    window.location.replace("/app/");
    return;
  }

  function endSession(message) {
    try { sessionStorage.removeItem("iug_auth"); } catch (_) {}
    try { sessionStorage.setItem("iug_flash", message || ""); } catch (_) {}
    window.location.replace("/app/");
  }

  const el = {
    scroll:   $("#scroll"),
    welcome:  $("#welcome"),
    whoami:   $("#whoami"),
    chips:    $("#chips"),
    composer: $("#composer"),
    input:    $("#q"),
    send:     $("#send"),
    remaining: $("#remainingMessages"),
    logout:   $("#logout"),
    portal:   $("#portalLink"),
  };

  const role = auth.role || "student";
  const MAX_QUESTIONS = 20;
  const RESET_READING_SECONDS = 7;
  const TYPEWRITER_DELAY_MS = 4.5;
  const questionCountKey = `iug_question_count:${role}:${auth.user_id || auth.student_id || "guest"}`;
  let completedQuestions = 0;
  let limitResetInProgress = false;
  let showNewConversationNotice = false;
  try {
    const storedCount = Number.parseInt(sessionStorage.getItem(questionCountKey) || "0", 10);
    completedQuestions = Number.isFinite(storedCount)
      ? Math.max(0, Math.min(MAX_QUESTIONS, storedCount))
      : 0;
    showNewConversationNotice = sessionStorage.getItem("iug_new_chat_notice") === "1";
    sessionStorage.removeItem("iug_new_chat_notice");
  } catch (_) {}
  const roleNames = { guest: "زائر", student: "طالب", employee: "موظف", admin: "أدمن" };
  const firstName = (auth.name || "").split(" ")[0] || roleNames[role];
  el.whoami.textContent = `${auth.name || roleNames[role]}${role === "guest" ? "" : ` · ${auth.user_id || auth.student_id}`}`;
  el.welcome.textContent = `أهلاً ${firstName} 👋\nأنا مساعد الجامعة الإسلامية بغزة. سأجيبك ضمن صلاحية ${roleNames[role]} فقط.`;
  if (role === "employee" || role === "admin") {
    el.portal.hidden = false;
    el.portal.href = role === "admin" ? "/app/admin.html" : "/app/employee.html";
    el.portal.textContent = role === "admin" ? "لوحة الإدارة" : "لوحة العمل";
  }
  const roleChips = document.querySelectorAll(".chip");
  if (role === "guest" && roleChips[0]) roleChips[0].remove();
  if (role !== "guest" && roleChips[0]) roleChips[0].hidden = false;
  if (role === "employee" && roleChips[0]) roleChips[0].textContent = "ابحث عن بيانات طالب أكاديمية";
  if (role === "admin" && roleChips[0]) roleChips[0].textContent = "ما حالة ملفات المعرفة؟";

  function updateRemainingCounter(countdownSeconds = null) {
    if (!el.remaining) return;
    const remaining = Math.max(0, MAX_QUESTIONS - completedQuestions);
    el.remaining.classList.toggle("is-last", countdownSeconds === null && remaining === 1);
    el.remaining.classList.toggle("is-countdown", countdownSeconds !== null);
    if (countdownSeconds !== null) {
      el.remaining.textContent = `محادثة جديدة خلال ${countdownSeconds} ث`;
      return;
    }
    el.remaining.textContent = remaining === 1
      ? "الرسالة الأخيرة"
      : `${remaining} رسالة متبقية`;
  }

  updateRemainingCounter();

  // ---------- lightweight, XSS-safe markdown (only what the bot emits) ------
  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function inline(s) {
    s = escapeHtml(s);
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");        // **bold**
    s = s.replace(/(https?:\/\/[^\s<]+)/g,
                  '<a href="$1" target="_blank" rel="noopener">$1</a>');
    s = s.replace(/([\w.+-]+@[\w-]+\.[\w.-]+)/g, '<a href="mailto:$1">$1</a>');
    return s;
  }
  // جداول Markdown لا تُعرض في فقاعات الشات — حوّلها لقائمة نقطية قبل التصيير
  // (تغطي البثّ الحيّ أيضاً حيث يصل الجدول تدريجياً من النموذج).
  function tablesToLists(text) {
    const lines = String(text).split("\n");
    const out = []; let i = 0;
    const isRow = (s) => /^\s*\|.*\|\s*$/.test(s);
    while (i < lines.length) {
      if (!isRow(lines[i])) { out.push(lines[i]); i++; continue; }
      const rows = [];
      while (i < lines.length && isRow(lines[i])) {
        const cells = lines[i].trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
        if (!cells.every(c => /^[:\- ]*$/.test(c))) rows.push(cells);  // تجاهل صف الفواصل
        i++;
      }
      if (!rows.length) continue;
      const headers = rows[0], data = rows.slice(1);
      if (!data.length) { out.push("- " + headers.filter(Boolean).join(" — ")); continue; }
      for (const row of data) {
        const rest = [];
        for (let j = 1; j < Math.min(headers.length, row.length); j++)
          if (row[j]) rest.push(`${headers[j]}: ${row[j]}`);
        out.push(`- **${row[0] || ""}**` + (rest.length ? ` — ${rest.join("، ")}` : ""));
      }
    }
    return out.join("\n");
  }

  function renderMarkdown(text) {
    const lines = tablesToLists(String(text)).split("\n");
    let html = "", listType = null, buf = [];
    const flush = () => {
      if (listType) { html += `<${listType}>${buf.join("")}</${listType}>`; buf = []; listType = null; }
    };
    for (const raw of lines) {
      const line = raw.trim();
      const bullet = line.match(/^[-•*]\s+(.*)/);
      const numbered = line.match(/^\d+[.)]\s+(.*)/);
      if (bullet) {
        if (listType !== "ul") { flush(); listType = "ul"; }
        buf.push(`<li>${inline(bullet[1])}</li>`);
      } else if (numbered) {
        if (listType !== "ol") { flush(); listType = "ol"; }
        buf.push(`<li>${inline(numbered[1])}</li>`);
      } else {
        flush();
        if (line) html += `<p>${inline(line)}</p>`;
      }
    }
    flush();
    return html;
  }

  // ---------- helpers ----------
  function bubble(text, who) {
    const wrap = document.createElement("div");
    wrap.className = `msg msg--${who}`;
    if (who === "bot") {
      const ava = document.createElement("span");
      ava.className = "msg__ava"; ava.textContent = "ج"; ava.setAttribute("aria-hidden", "true");
      wrap.appendChild(ava);
    }
    const b = document.createElement("div");
    b.className = "msg__bubble";
    // bot output is trusted-format markdown (escaped first); user text stays plain
    if (who === "bot") b.innerHTML = renderMarkdown(text);
    else b.textContent = text;
    wrap.appendChild(b);
    el.scroll.appendChild(wrap);
    scrollToEnd();
    return b;
  }

  function typing() {
    const wrap = document.createElement("div");
    wrap.className = "msg msg--bot";
    wrap.innerHTML =
      '<span class="msg__ava" aria-hidden="true">ج</span>' +
      '<div class="msg__bubble msg__typing"><span></span><span></span><span></span></div>';
    el.scroll.appendChild(wrap);
    scrollToEnd();
    return wrap;
  }

  function scrollToEnd() { el.scroll.scrollTo({ top: el.scroll.scrollHeight, behavior: "smooth" }); }

  const nextPaint = () => new Promise((resolve) => window.requestAnimationFrame(resolve));

  async function appendAnswerProgressively(state, text, dots, maxFrames) {
    const chars = Array.from(String(text || ""));
    if (!chars.length) return;
    if (!state.bubble) {
      dots.remove();
      state.bubble = bubble("", "bot");
    }
    const charsPerFrame = Math.max(1, Math.ceil(chars.length / maxFrames));
    for (let start = 0; start < chars.length; start += charsPerFrame) {
      state.full += chars.slice(start, start + charsPerFrame).join("");
      state.bubble.innerHTML = renderMarkdown(state.full);
      scrollToEnd();
      if (start + charsPerFrame < chars.length) await nextPaint();
    }
  }

  if (showNewConversationNotice) {
    bubble("بدأت محادثة جديدة بسجل فارغ. يمكنك طرح سؤالك الآن.", "bot");
  }

  // ---------- send ----------
  let busy = false;

  async function resetConversationAfterLimit() {
    if (limitResetInProgress) return;
    limitResetInProgress = true;
    el.input.disabled = true;
    el.send.disabled = true;
    try {
      for (let seconds = RESET_READING_SECONDS; seconds > 0; seconds -= 1) {
        updateRemainingCounter(seconds);
        await new Promise((resolve) => window.setTimeout(resolve, 1000));
      }
      if (role === "guest") {
        guestHistory.length = 0;
      } else {
        const res = await fetch("/api/sessions/me/history", {
          method: "DELETE",
          headers: { Authorization: "Bearer " + auth.token },
        });
        if (res.status === 401) {
          endSession("انتهت صلاحية جلستك، سجّل الدخول من جديد.");
          return;
        }
        if (!res.ok) throw new Error("history clear failed");
      }
      completedQuestions = 0;
      try { sessionStorage.setItem(questionCountKey, "0"); } catch (_) {}
      try { sessionStorage.setItem("iug_new_chat_notice", "1"); } catch (_) {}
      window.location.reload();
    } catch (_) {
      limitResetInProgress = false;
      updateRemainingCounter();
      el.input.disabled = false;
      el.send.disabled = false;
      bubble(
        "⚠️ تعذّر مسح سجل المحادثة، لذلك لم أُحدّث الصفحة. اضغط إرسال لإعادة محاولة المسح.",
        "bot"
      );
    }
  }

  async function ask(question) {
    if (busy) return;
    if (completedQuestions >= MAX_QUESTIONS) {
      await resetConversationAfterLimit();
      return;
    }
    if (!question.trim()) return;
    busy = true;
    el.send.disabled = true;
    if (el.chips) el.chips.remove();

    bubble(question, "me");
    el.input.value = "";
    const dots = typing();

    try {
      const completed = await streamAsk(question, dots);
      if (completed) {
        completedQuestions += 1;
        try {
          sessionStorage.setItem(questionCountKey, String(completedQuestions));
        } catch (_) {}
        updateRemainingCounter();
        if (completedQuestions >= MAX_QUESTIONS) {
          await resetConversationAfterLimit();
        }
      }
    } catch (_) {
      dots.remove();
      bubble("⚠️ تعذّر الاتصال بالخادم — تحقّق من الإنترنت وحاول مجدداً.", "bot");
    } finally {
      busy = false;
      if (!limitResetInProgress && completedQuestions < MAX_QUESTIONS) {
        el.input.disabled = false;
        el.send.disabled = false;
        el.input.focus();
      }
    }
  }

  // Stream: render the answer as it arrives, growing the same bubble.
  async function streamAsk(question, dots) {
    const isGuest = role === "guest" || !auth.token;
    const endpoint = isGuest ? "/api/chat/guest/stream" : "/api/chat/student/stream";
    const headers = { "Content-Type": "application/json" };
    const requestBody = { question };
    if (isGuest) {
      requestBody.history = guestHistory.slice(-5);
      requestBody.conversation_id = guestConversationId;
    } else {
      headers.Authorization = "Bearer " + auth.token;
    }
    const res = await fetch(endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify(requestBody),
    });
    if (res.status === 401) {            // token missing/expired → re-login
      dots.remove();
      endSession("انتهت صلاحية جلستك، سجّل الدخول من جديد.");
      return false;
    }
    if (!res.ok || !res.body) {          // pre-stream error (e.g. 429) = JSON
      dots.remove();
      let data = null; try { data = await res.json(); } catch (_) {}
      bubble("⚠️ " + ((data && data.error && data.error.message) ||
                      "تعذّر الحصول على إجابة. حاول مجدداً."), "bot");
      return false;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const state = {
      full: "",
      visible: "",
      bubble: null,
      completed: false,
      error: null,
      finalAnswer: null,
      animation: null,
    };
    let buffer = "";

    const paintVisible = () => {
      if (!state.visible) return;
      if (!state.bubble) {
        dots.remove();
        state.bubble = bubble("", "bot");
      }
      state.bubble.classList.add("is-streaming");
      state.bubble.innerHTML = renderMarkdown(state.visible);
      scrollToEnd();
    };

    // Providers are allowed to coalesce many tokens in one network delta.
    // Drain that delta through a visual queue so even a 2,000-character burst
    // remains visibly progressive instead of appearing in one browser paint.
    const animateToLatest = () => {
      if (state.animation) return state.animation;
      if (state.visible.length >= state.full.length) return Promise.resolve();
      state.animation = new Promise((resolve) => {
        const step = () => {
          const remaining = state.full.length - state.visible.length;
          if (remaining <= 0) {
            state.animation = null;
            resolve();
            return;
          }
          // Paint exactly one character per tick. Provider SSE events may
          // contain hundreds of characters, but the user sees a stable
          // typewriter instead of a sudden network-sized burst.
          const charsPerFrame = 1;
          state.visible += state.full.slice(
            state.visible.length,
            state.visible.length + charsPerFrame
          );
          paintVisible();
          window.setTimeout(step, TYPEWRITER_DELAY_MS);
        };
        window.setTimeout(step, TYPEWRITER_DELAY_MS);
      });
      return state.animation;
    };

    const applyEvent = (block) => {
      const data = block
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) return;
      let event;
      try { event = JSON.parse(data); } catch (_) { return; }
      if (event.type === "response.created") {
        if (event.conversation_id) guestConversationId = event.conversation_id;
      } else if (event.type === "response.output_text.delta") {
        state.full += String(event.delta || "");
        animateToLatest();
      } else if (event.type === "response.output_text.reset") {
        state.full = "";
        state.visible = "";
        state.finalAnswer = null;
        if (state.bubble) state.bubble.innerHTML = "";
      } else if (event.type === "response.completed") {
        if (Object.prototype.hasOwnProperty.call(event, "output_text")) {
          state.finalAnswer = String(event.output_text || "");
          if (state.finalAnswer !== state.full) {
            state.full = state.finalAnswer;
            if (!state.finalAnswer.startsWith(state.visible)) {
              state.visible = "";
              if (state.bubble) state.bubble.innerHTML = "";
            }
          }
        }
        state.completed = true;
        animateToLatest();
        if (event.conversation_id) guestConversationId = event.conversation_id;
      } else if (event.type === "error") {
        state.error = String(event.message || "تعذّر إكمال الإجابة. حاول مرة أخرى.");
        state.visible = "";
        state.full = state.error.startsWith("⚠️") ? state.error : "⚠️ " + state.error;
        animateToLatest();
      }
    };

    const drainEvents = (final = false) => {
      for (;;) {
        const match = /\r?\n\r?\n/.exec(buffer);
        if (!match) break;
        applyEvent(buffer.slice(0, match.index));
        buffer = buffer.slice(match.index + match[0].length);
      }
      if (final && buffer.trim()) {
        applyEvent(buffer);
        buffer = "";
      }
    };

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      drainEvents();
    }
    buffer += decoder.decode();
    drainEvents(true);
    if (!state.completed && !state.error) {
      state.error = "انقطع البث قبل اكتمال الإجابة. حاول مرة أخرى.";
      state.visible = "";
      state.full = "⚠️ " + state.error;
    }
    await animateToLatest();
    if (state.bubble) state.bubble.classList.remove("is-streaming");
    if (!state.bubble) {
      dots.remove();
      bubble("لم أستطع إيجاد إجابة.", "bot");
      return false;
    }
    if (isGuest && state.completed && state.full.trim()) {
      guestHistory.push({ user: question, assistant: state.full });
      if (guestHistory.length > 5) guestHistory.shift();
    }
    return state.completed && !state.error && Boolean(state.full.trim());
  }

  // Compatibility fallback for clients or deployments that do not expose SSE.
  // الزوار بلا جلسات على الخادم — نحمل آخر 5 أدوار محلياً ونرسلها مع كل
  // سؤال ليفهم البوت المتابعات («هل ممكن انقبل بالتمريض؟» بعد ذكر المعدل).
  const guestHistory = [];
  const newGuestConversationId = () => {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      const bytes = new Uint8Array(16);
      window.crypto.getRandomValues(bytes);
      return Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
    }
    // The ID is only a cache namespace, never a credential. This fallback
    // keeps old/non-secure browser contexts functional when Web Crypto is absent.
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}-${Math.random().toString(36).slice(2)}`;
  };
  let guestConversationId = newGuestConversationId();
  async function plainAsk(question, dots) {
    const res = await fetch("/api/chat/guest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: guestHistory.slice(-5),
        conversation_id: guestConversationId,
      }),
    });
    let data = null; try { data = await res.json(); } catch (_) {}
    dots.remove();
    if (res.ok && data) {
      if (data.conversation_id) guestConversationId = data.conversation_id;
      const answer = data.answer || "لم أستطع إيجاد إجابة.";
      const state = { full: "", bubble: null };
      await appendAnswerProgressively(state, answer, dots, 24);
      guestHistory.push({ user: question, assistant: answer });
      if (guestHistory.length > 5) guestHistory.shift();
      return true;
    } else {
      bubble("⚠️ " + ((data && data.error && data.error.message) ||
                      "تعذّر الحصول على إجابة. حاول مجدداً."), "bot");
      return false;
    }
  }

  el.composer.addEventListener("submit", (e) => { e.preventDefault(); ask(el.input.value); });
  document.querySelectorAll(".chip").forEach((c) =>
    c.addEventListener("click", () => ask(c.textContent))
  );
  if (completedQuestions >= MAX_QUESTIONS) {
    window.setTimeout(() => resetConversationAfterLimit(), 0);
  }

  // ---------- logout ----------
  el.logout.addEventListener("click", () => {
    sessionStorage.removeItem("iug_auth");
    window.location.replace("/app/");
  });

  el.input.focus();
})();
