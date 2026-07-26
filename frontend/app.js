/* ============================================================
   بوابة الطالب — auth flow interactions
   Vanilla JS, no dependencies.
   حالياً: الدخول للزائر فقط. منطق تسجيل الدخول/الحساب
   موجود تحت بكومنت جاهز لإعادة التفعيل لاحقاً.
   ============================================================ */
(() => {
  "use strict";

  // ---------- Guest entry (active) ----------
  const guestBtn = document.getElementById("guestEntry");
  if (guestBtn) {
    guestBtn.addEventListener("click", () => {
      guestBtn.classList.add("is-loading");
      guestBtn.disabled = true;

      try {
        sessionStorage.setItem("iug_auth", JSON.stringify({
          user_id: "guest",
          student_id: "guest",
          name: "زائر",
          role: "guest",
          token: "",
        }));
      } catch (_) {
        // Storage unavailable (private browsing) — still proceed to chat,
        // the chat page will re-prompt if it truly needs the session.
      }

      window.location.href = "/app/chat.html";
    });
  }

  /* ============================================================
     TODO: تسجيل الدخول / إنشاء حساب — معطّل مؤقتاً.
     لإعادة التفعيل: احذف تعليق /* * / هذا بالكامل، وفعّل الماركب
     المقابل بـ index.html (نفس التعليق هناك)، وتأكد إن العناصر
     التالية موجودة بالـ DOM: #card #thumb .switch__opt #authForm
     #name #major #gpa #rank #academic_status #student_id
     #identifierLabel #password #eye #submit #formMsg [data-foot] [data-goto]

  const $ = (sel, root = document) => root.querySelector(sel);
  const API = ""; // same origin (served by FastAPI at /app/)

  const el = {
    card:    $("#card"),
    switch:  $(".switch"),
    thumb:   $("#thumb"),
    opts:    document.querySelectorAll(".switch__opt"),
    form:    $("#authForm"),
    name:    $("#name"),
    major:   $("#major"),
    gpa:     $("#gpa"),
    rank:    $("#rank"),
    status:  $("#academic_status"),
    id:      $("#student_id"),
    idLabel: $("#identifierLabel"),
    pass:    $("#password"),
    eye:     $("#eye"),
    submit:  $("#submit"),
    label:   $(".submit__label"),
    msg:     $("#formMsg"),
    foots:   document.querySelectorAll("[data-foot]"),
    registerSections: document.querySelectorAll(".only-register"),
    registerControls: document.querySelectorAll(".only-register input, .only-register select"),
  };

  let mode = "login"; // 'login' | 'register'
  setRegistrationAvailability(false);

  // Show a one-time message handed over from the chat page (e.g. expired token).
  try {
    const flash = sessionStorage.getItem("iug_flash");
    if (flash) { showMessage(flash, "err"); sessionStorage.removeItem("iug_flash"); }
  } catch (_) {}

  // ---------- mode switching (login <-> register) ----------
  const COPY = {
    login:    { btn: "تسجيل الدخول",  pass: "current-password" },
    register: { btn: "إنشاء الحساب",  pass: "new-password" },
  };

  function setMode(next) {
    if (next === mode) return;
    mode = next;
    const isRegister = mode === "register";
    setRegistrationAvailability(isRegister);
    el.card.classList.toggle("mode-register", isRegister);
    el.switch.classList.toggle("is-register", isRegister);
    el.opts.forEach((o) => {
      const active = o.dataset.mode === mode;
      o.classList.toggle("is-active", active);
      o.setAttribute("aria-selected", String(active));
      o.tabIndex = active ? 0 : -1;
    });
    el.label.textContent = COPY[mode].btn;
    el.pass.setAttribute("autocomplete", COPY[mode].pass);
    el.idLabel.textContent = mode === "register" ? "الرقم الجامعي" : "الرقم الجامعي أو الوظيفي";
    el.id.placeholder = mode === "register" ? "مثال: 120210001" : "مثال: 120210001 أو EMP-1001";
    el.foots.forEach((f) => (f.hidden = f.dataset.foot !== mode));
    clearMessage();
    clearErrors();
  }

  function setRegistrationAvailability(available) {
    el.registerControls.forEach((control) => { control.disabled = !available; });
    el.registerSections.forEach((section) => {
      section.inert = !available;
      section.setAttribute("aria-hidden", String(!available));
    });
  }

  el.opts.forEach((o) => o.addEventListener("click", () => setMode(o.dataset.mode)));
  el.switch.addEventListener("keydown", (event) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = [...el.opts];
    const current = tabs.indexOf(document.activeElement);
    let target = current;
    if (event.key === "Home") target = 0;
    else if (event.key === "End") target = tabs.length - 1;
    else if (event.key === "ArrowRight") target = (current - 1 + tabs.length) % tabs.length;
    else target = (current + 1) % tabs.length;
    tabs[target].focus();
    setMode(tabs[target].dataset.mode);
  });
  document.querySelectorAll("[data-goto]").forEach((a) =>
    a.addEventListener("click", (e) => { e.preventDefault(); setMode(a.dataset.goto); })
  );

  // ---------- input polish ----------
  el.id.addEventListener("input", () => {
    if (mode === "register") {
      const clean = el.id.value.replace(/\D+/g, "");
      if (clean !== el.id.value) el.id.value = clean;
    }
    clearFieldError(el.id);
  });
  el.name.addEventListener("input", () => clearFieldError(el.name));
  el.major.addEventListener("input", () => clearFieldError(el.major));
  el.gpa.addEventListener("input", () => clearFieldError(el.gpa));
  el.rank.addEventListener("input", () => clearFieldError(el.rank));
  el.status.addEventListener("change", () => clearFieldError(el.status));
  el.pass.addEventListener("input", () => clearFieldError(el.pass));

  el.eye.addEventListener("click", () => {
    const show = el.pass.type === "password";
    el.pass.type = show ? "text" : "password";
    el.eye.classList.toggle("is-on", show);
    el.eye.setAttribute("aria-label", show ? "إخفاء كلمة المرور" : "إظهار كلمة المرور");
  });

  // ---------- validation ----------
  function fieldOf(input) { return input.closest(".field"); }

  function setFieldError(input, message) {
    const field = fieldOf(input);
    field.classList.add("has-error");
    input.setAttribute("aria-invalid", "true");
    const err = field.querySelector(".field__err");
    if (err) err.textContent = message;
  }
  function clearFieldError(input) {
    const field = fieldOf(input);
    field.classList.remove("has-error");
    input.removeAttribute("aria-invalid");
    const err = field.querySelector(".field__err");
    if (err) err.textContent = "";
  }
  function clearErrors() {
    [el.name, el.major, el.gpa, el.rank, el.status, el.id, el.pass].forEach(clearFieldError);
  }

  function validate() {
    let ok = true;
    if (mode === "register" && el.name.value.trim().length < 2) {
      setFieldError(el.name, "أدخل اسمك (حرفان على الأقل)."); ok = false;
    }
    if (mode === "register" && el.major.value.trim().length < 2) {
      setFieldError(el.major, "أدخل تخصصك."); ok = false;
    }
    const gpa = Number(el.gpa.value);
    if (mode === "register" && (el.gpa.value === "" || !Number.isFinite(gpa) || gpa < 0 || gpa > 100)) {
      setFieldError(el.gpa, "أدخل معدلاً صحيحاً بين 0 و100."); ok = false;
    }
    const rank = Number(el.rank.value);
    if (mode === "register" && (el.rank.value === "" || !Number.isInteger(rank) || rank < 1)) {
      setFieldError(el.rank, "أدخل ترتيباً صحيحاً يبدأ من 1."); ok = false;
    }
    if (mode === "register" && !el.status.value) {
      setFieldError(el.status, "اختر حالتك الأكاديمية."); ok = false;
    }
    const validId = mode === "register"
      ? /^\d{3,20}$/.test(el.id.value)
      : /^[A-Za-z0-9._-]{3,40}$/.test(el.id.value);
    if (!validId) {
      setFieldError(el.id, mode === "register"
        ? "الرقم الجامعي أرقام فقط (3 خانات على الأقل)."
        : "أدخل رقماً جامعياً أو وظيفياً صحيحاً.");
      ok = false;
    }
    if (el.pass.value.length < 4) {
      setFieldError(el.pass, "كلمة المرور 4 أحرف على الأقل."); ok = false;
    }
    if (!ok) el.form.querySelector('[aria-invalid="true"]')?.focus();
    return ok;
  }

  // ---------- messages ----------
  function showMessage(text, kind) {
    el.msg.textContent = text;
    el.msg.className = "form__msg show " + (kind || "");
    el.msg.setAttribute("aria-live", kind === "err" ? "assertive" : "polite");
  }
  function clearMessage() { el.msg.textContent = ""; el.msg.className = "form__msg"; }

  // ---------- submit (with button morph) ----------
  let busy = false;

  async function onSubmit(e) {
    e.preventDefault();
    if (busy) return;
    clearMessage();
    if (!validate()) return;

    busy = true;
    el.submit.classList.add("is-loading");
    el.submit.disabled = true;
    el.form.setAttribute("aria-busy", "true");

    const path = mode === "login" ? "/api/auth/login" : "/api/auth/register";
    const payload = { password: el.pass.value };
    if (mode === "register" || /^\d+$/.test(el.id.value)) payload.student_id = el.id.value;
    else payload.identifier = el.id.value;
    if (mode === "register") {
      payload.name = el.name.value.trim();
      payload.major = el.major.value.trim();
      payload.gpa = Number(el.gpa.value);
      payload.rank = Number(el.rank.value);
      payload.academic_status = el.status.value;
    }

    try {
      const res = await postJSON(API + path, payload);
      const started = performance.now();
      await minDelay(started, 550);

      if (res.ok) {
        onSuccess(res.data);
      } else {
        onFailure(res.status, res.data);
      }
    } catch (err) {
      onNetworkError();
    } finally {
      busy = false;
      el.form.removeAttribute("aria-busy");
    }
  }

  function onSuccess(data) {
    el.submit.classList.remove("is-loading");
    const name = (data && data.profile && data.profile.name) || "";

    let stored = false;
    try {
      sessionStorage.setItem("iug_auth", JSON.stringify({
        student_id: (data && data.student_id) || el.id.value,
        user_id: (data && data.user_id) || (data && data.student_id) || el.id.value,
        role: (data && data.role) || "student",
        must_change_password: Boolean(data && data.must_change_password),
        name: name,
        profile: (data && data.profile) || {},
        token: (data && data.access_token) || "",
      }));
      stored = sessionStorage.getItem("iug_auth") !== null;
    } catch (_) {
      stored = false;
    }

    if (!stored) {
      resetButton();
      showMessage("تعذّر حفظ جلستك في المتصفح — أوقف وضع التصفّح الخاص أو فعّل التخزين ثم حاول مجدداً.", "err");
      return;
    }

    el.submit.classList.add("is-done");
    const greet = mode === "login" ? "مرحباً بعودتك" : "تم إنشاء حسابك";
    showMessage(name ? `${greet}، ${name} — جارٍ التحويل…` : "جارٍ التحويل…", "ok");
    const role = (data && data.role) || "student";
    const destination = role === "admin"
      ? "/app/admin.html"
      : role === "employee"
        ? "/app/employee.html"
        : "/app/chat.html";
    setTimeout(() => { window.location.href = destination; }, 900);
  }

  function onFailure(status, data) {
    resetButton();
    const error = (data && data.error) || {};
    if (status === 422 && Array.isArray(error.details)) {
      error.details.forEach((d) => {
        const input = {
          name: el.name,
          major: el.major,
          gpa: el.gpa,
          rank: el.rank,
          academic_status: el.status,
          student_id: el.id,
          password: el.pass,
        }[d.field];
        if (input) setFieldError(input, d.message);
      });
      showMessage("تحقّق من الحقول المُعلّمة.", "err");
    } else {
      showMessage(error.message || "تعذّر إتمام العملية. حاول مجدداً.", "err");
    }
  }

  function onNetworkError() {
    resetButton();
    showMessage("تعذّر الاتصال بالخادم — تحقّق من الإنترنت وحاول مجدداً.", "err");
  }

  function resetButton() {
    el.submit.classList.remove("is-loading", "is-done");
    el.submit.disabled = false;
    el.form.removeAttribute("aria-busy");
  }

  async function postJSON(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let data = null;
    try { data = await res.json(); } catch (_) {}
    return { ok: res.ok, status: res.status, data };
  }
  function minDelay(start, ms) {
    const elapsed = performance.now() - start;
    return elapsed >= ms ? Promise.resolve() : new Promise((r) => setTimeout(r, ms - elapsed));
  }

  el.form.addEventListener("submit", onSubmit);

  ============================================================ */
})();
