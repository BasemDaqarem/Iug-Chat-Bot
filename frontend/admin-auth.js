(() => {
  "use strict";

  const page = document.body.dataset.authPage;
  const formMsg = document.getElementById("formMsg");
  const submit = document.getElementById("submit");

  function readSession() {
    try {
      return JSON.parse(sessionStorage.getItem("iug_auth") || "null");
    } catch (_) {
      return null;
    }
  }

  function saveSession(data, existing = {}) {
    const session = {
      user_id: data.user_id || data.student_id || existing.user_id || "",
      student_id: data.student_id || data.user_id || existing.student_id || "",
      name: data.profile?.name || existing.name || "الأدمن",
      role: data.role || existing.role || "",
      must_change_password: Boolean(data.must_change_password),
      token: data.access_token || existing.token || "",
    };
    sessionStorage.setItem("iug_auth", JSON.stringify(session));
    return session;
  }

  function clearSession(message = "") {
    sessionStorage.removeItem("iug_auth");
    if (message) sessionStorage.setItem("iug_flash", message);
  }

  function showMessage(message, error = true) {
    formMsg.textContent = message;
    formMsg.className = `form__msg ${error ? "err" : "ok"}`;
    formMsg.setAttribute("aria-live", error ? "assertive" : "polite");
  }

  function setBusy(busy) {
    submit.disabled = busy;
    submit.classList.toggle("is-loading", busy);
  }

  async function requestJSON(path, options = {}) {
    const response = await fetch(path, options);
    let data = null;
    try {
      data = await response.json();
    } catch (_) {}
    return { response, data };
  }

  function errorMessage(data, fallback) {
    return data?.error?.message || fallback;
  }

  async function verifyAdminSession(session) {
    if (!session?.token || session.role !== "admin") return null;
    const { response, data } = await requestJSON("/api/auth/me", {
      headers: { Authorization: `Bearer ${session.token}` },
    });
    if (!response.ok || data?.role !== "admin") return null;
    return saveSession(data, session);
  }

  async function initializeLogin() {
    const flash = sessionStorage.getItem("iug_flash");
    if (flash) {
      showMessage(flash);
      sessionStorage.removeItem("iug_flash");
    }

    const existing = await verifyAdminSession(readSession());
    if (existing) {
      location.replace(
        existing.must_change_password
          ? "/app/change-password.html"
          : "/app/admin.html"
      );
      return;
    }
    clearSession();

    const form = document.getElementById("adminLoginForm");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      showMessage("", false);

      const identifier = form.elements.identifier.value.trim();
      const password = form.elements.password.value;
      if (identifier.length < 3 || password.length < 4) {
        showMessage("أدخل معرّف الأدمن وكلمة المرور.");
        return;
      }

      setBusy(true);
      try {
        const { response, data } = await requestJSON("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ identifier, password }),
        });
        if (!response.ok) {
          showMessage(errorMessage(data, "تعذّر تسجيل الدخول."));
          return;
        }
        if (data?.role !== "admin") {
          clearSession();
          showMessage("هذا الحساب لا يملك صلاحية الدخول إلى لوحة الإدارة.");
          return;
        }

        const session = saveSession(data);
        location.replace(
          session.must_change_password
            ? "/app/change-password.html"
            : "/app/admin.html"
        );
      } catch (_) {
        showMessage("تعذّر الاتصال بالخادم. حاول مجدداً.");
      } finally {
        setBusy(false);
      }
    });
  }

  async function initializePasswordChange() {
    const session = await verifyAdminSession(readSession());
    if (!session) {
      clearSession("سجّل الدخول إلى حساب الأدمن أولاً.");
      location.replace("/app/admin-login.html");
      return;
    }
    if (!session.must_change_password) {
      location.replace("/app/admin.html");
      return;
    }

    document.getElementById("logout").addEventListener("click", () => {
      clearSession();
      location.replace("/app/admin-login.html");
    });

    const form = document.getElementById("changePasswordForm");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      showMessage("", false);

      const currentPassword = form.elements.current_password.value;
      const newPassword = form.elements.new_password.value;
      const confirmation = form.elements.confirm_password.value;
      if (newPassword.length < 8) {
        showMessage("كلمة المرور الجديدة يجب أن تتكون من 8 أحرف على الأقل.");
        return;
      }
      if (newPassword !== confirmation) {
        showMessage("تأكيد كلمة المرور غير مطابق.");
        return;
      }
      if (currentPassword === newPassword) {
        showMessage("اختر كلمة مرور جديدة مختلفة عن الحالية.");
        return;
      }

      setBusy(true);
      try {
        const { response, data } = await requestJSON("/api/auth/change-password", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${session.token}`,
          },
          body: JSON.stringify({
            current_password: currentPassword,
            new_password: newPassword,
          }),
        });
        if (!response.ok) {
          if (response.status === 401 && data?.error?.code !== "CURRENT_PASSWORD_INVALID") {
            clearSession("انتهت صلاحية الجلسة. سجّل الدخول مجدداً.");
            location.replace("/app/admin-login.html");
            return;
          }
          showMessage(errorMessage(data, "تعذّر تغيير كلمة المرور."));
          return;
        }

        saveSession(data, session);
        location.replace("/app/admin.html");
      } catch (_) {
        showMessage("تعذّر الاتصال بالخادم. حاول مجدداً.");
      } finally {
        setBusy(false);
      }
    });
  }

  if (page === "admin-login") {
    initializeLogin();
  } else if (page === "change-password") {
    initializePasswordChange();
  }
})();
