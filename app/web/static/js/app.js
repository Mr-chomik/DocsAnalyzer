/* DocsAnalyzer — поведение интерфейса поверх HTMX.
   Бизнес-логики здесь нет: панели, composer, модальные окна, тосты. */
(function () {
  "use strict";

  const root = document.documentElement;
  const MOBILE = "(max-width: 1000px)";

  const chat = () => document.getElementById("chat-stream");
  const isMobile = () => window.matchMedia(MOBILE).matches;

  function savePanels() {
    try {
      localStorage.setItem(
        "da.panels",
        JSON.stringify({
          sidebar: root.classList.contains("sidebar-collapsed"),
          context: root.classList.contains("context-collapsed"),
        })
      );
    } catch (error) {}
  }

  function closeDrawers() {
    document.body.classList.remove("sidebar-open", "context-open");
  }

  function toggleSidebar() {
    if (isMobile()) {
      document.body.classList.toggle("sidebar-open");
      document.body.classList.toggle("context-open", false);
      return;
    }
    root.classList.toggle("sidebar-collapsed");
    savePanels();
  }

  function toggleContext() {
    if (isMobile()) {
      document.body.classList.toggle("context-open");
      document.body.classList.toggle("sidebar-open", false);
      return;
    }
    root.classList.toggle("context-collapsed");
    savePanels();
  }

  function openContext() {
    if (isMobile()) {
      document.body.classList.add("context-open");
      document.body.classList.remove("sidebar-open");
      return;
    }
    root.classList.remove("context-collapsed");
    savePanels();
  }

  function scrollChat() {
    const stream = chat();
    if (stream) stream.scrollTop = stream.scrollHeight;
  }

  function autogrow(el) {
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }

  function selectedFiles(input) {
    return input && input.files ? Array.from(input.files) : [];
  }

  function replaceFiles(input, files) {
    if (!input) return;
    try {
      const transfer = new DataTransfer();
      files.forEach((file) => transfer.items.add(file));
      input.files = transfer.files;
    } catch (error) {
      // Браузер не разрешает менять FileList: лимит всё равно проверит сервер.
    }
  }

  function fileExtension(file) {
    const parts = String(file.name || "").toLowerCase().split(".");
    return parts.length > 1 ? parts.pop() : "";
  }

  function allowedTypes(input) {
    return String(input && input.dataset ? input.dataset.fileTypes : "")
      .split(",")
      .map((type) => type.trim().toLowerCase())
      .filter(Boolean);
  }

  function renderFiles(input, limitReached, typeRejected) {
    const form = input && input.closest ? input.closest(".composer") : null;
    if (!form) return;
    const attach = form.querySelector(".attach");
    const preview = form.querySelector("[data-file-preview]");
    const template = form.querySelector("[data-file-template]");
    const limit = form.querySelector("[data-file-limit]");
    const typeHint = form.querySelector("[data-file-type]");
    const files = selectedFiles(input);
    if (attach) attach.classList.toggle("has-file", files.length > 0);
    if (limit) limit.hidden = !limitReached;
    if (typeHint) typeHint.hidden = !typeRejected;
    if (!preview || !template) return;
    preview.replaceChildren();
    files.forEach((file, index) => {
      const node = template.content.firstElementChild.cloneNode(true);
      const name = node.querySelector("[data-file-item-name]");
      if (name) {
        name.textContent = file.name;
        name.title = file.name;
      }
      const remove = node.querySelector("[data-file-remove]");
      if (remove) {
        remove.addEventListener("click", () => {
          const rest = selectedFiles(input).filter((_, i) => i !== index);
          replaceFiles(input, rest);
          renderFiles(input, false, false);
        });
      }
      preview.appendChild(node);
    });
    preview.hidden = files.length === 0;
  }

  const TOAST_DURATION_MS = 4200;
  const TOAST_ERROR_DURATION_MS = 6000;

  function toast(node) {
    if (!node || node.dataset.toastBound === "1") return;
    node.dataset.toastBound = "1";
    const delay = node.classList.contains("toast-error")
      ? TOAST_ERROR_DURATION_MS
      : TOAST_DURATION_MS;
    setTimeout(() => {
      node.classList.add("leaving");
      setTimeout(() => node.remove(), 200);
    }, delay);
  }

  function bindToasts(scope) {
    if (!scope || !scope.querySelectorAll) return;
    if (scope.classList && scope.classList.contains("toast")) toast(scope);
    scope.querySelectorAll(".toast").forEach(toast);
  }

  function observeToasts() {
    const toastRoot = document.getElementById("toast-root");
    if (!toastRoot) return;
    bindToasts(toastRoot);
    if (toastRoot.dataset.toastObserver === "1") return;
    toastRoot.dataset.toastObserver = "1";
    // HTMX вставляет OOB-тосты в #toast-root, а afterSwap получает основной
    // target, поэтому новые узлы ловим наблюдением за самим контейнером.
    const observer = new MutationObserver(() => bindToasts(toastRoot));
    observer.observe(toastRoot, { childList: true, subtree: true });
  }

  function bindComposer(scope) {
    scope.querySelectorAll("[data-autogrow]").forEach((el) => {
      if (el.dataset.bound === "1") return;
      el.dataset.bound = "1";
      autogrow(el);
      el.addEventListener("input", () => autogrow(el));
      el.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
          event.preventDefault();
          const form = el.closest("form");
          if (form) form.requestSubmit();
        }
      });
    });

    scope.querySelectorAll("[data-file-input]").forEach((input) => {
      if (input.dataset.bound === "1") return;
      input.dataset.bound = "1";
      input.addEventListener("change", () => {
        const maxFiles = Number(input.dataset.maxFiles) || 3;
        const allowed = allowedTypes(input);
        const files = selectedFiles(input);
        const valid = allowed.length
          ? files.filter((file) => allowed.includes(fileExtension(file)))
          : files;
        const typeRejected = valid.length !== files.length;
        const tooMany = valid.length > maxFiles;
        if (typeRejected || tooMany) replaceFiles(input, valid.slice(0, maxFiles));
        renderFiles(input, tooMany, typeRejected);
      });
      renderFiles(input, false, false);
    });
  }

  function closeModal() {
    const modal = document.getElementById("modal-root");
    if (modal) modal.innerHTML = "";
  }

  const GROUPS_KEY = "da.collapsed-groups";

  function readCollapsedGroups() {
    try {
      const raw = localStorage.getItem(GROUPS_KEY);
      const value = raw ? JSON.parse(raw) : [];
      return Array.isArray(value) ? value : [];
    } catch (error) {
      return [];
    }
  }

  function saveCollapsedGroups(labels) {
    try {
      localStorage.setItem(GROUPS_KEY, JSON.stringify(labels));
    } catch (error) {}
  }

  function bindDialogGroups(scope) {
    if (!scope || !scope.querySelectorAll) return;
    const collapsed = new Set(readCollapsedGroups());
    scope.querySelectorAll("details.dialog-group").forEach((group) => {
      if (group.dataset.bound === "1") return;
      group.dataset.bound = "1";
      const label = group.dataset.group || "";
      const hasActive = Boolean(group.querySelector(".dialog-link.active"));
      group.open = hasActive || !collapsed.has(label);
      group.addEventListener("toggle", () => {
        const current = new Set(readCollapsedGroups());
        if (group.open) current.delete(label);
        else current.add(label);
        saveCollapsedGroups(Array.from(current));
      });
    });
  }

  document.addEventListener("click", (event) => {
    const example = event.target.closest("[data-example]");
    if (example) {
      const field = document.querySelector(".composer-field textarea");
      if (field) {
        field.value = example.dataset.example;
        field.dispatchEvent(new Event("input"));
        field.focus();
      }
      return;
    }

    const action = event.target.closest("[data-action]");
    if (action) {
      const name = action.dataset.action;
      if (name === "close-modal") closeModal();
      else if (name === "close-panels") closeDrawers();
      else if (name === "toggle-sidebar") toggleSidebar();
      else if (name === "toggle-context") toggleContext();
      else if (name === "open-context") openContext();
      return;
    }

    if (event.target.classList && event.target.classList.contains("modal-backdrop")) {
      closeModal();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeModal();
      closeDrawers();
    }
  });

  window.addEventListener("resize", () => {
    if (!isMobile()) closeDrawers();
  });

  function resetComposer(form) {
    if (!form) return;
    const field = form.querySelector("textarea");
    if (field) {
      field.value = "";
      autogrow(field);
    }
    const input = form.querySelector("[data-file-input]");
    if (input) input.value = "";
    renderFiles(input, false, false);
  }

  document.addEventListener("htmx:afterRequest", (event) => {
    if (!event.detail || !event.detail.successful) return;
    const form = event.target.closest ? event.target.closest(".composer") : null;
    if (form) resetComposer(form);
  });

  document.addEventListener("htmx:afterSwap", (event) => {
    const target = event.detail && event.detail.target;
    if (!target) return;
    bindComposer(target);
    bindDialogGroups(target);
    bindToasts(target);
    observeToasts();
    if (target.id === "chat-stream") {
      const empty = target.querySelector(".empty-chat");
      if (empty) empty.remove();
      scrollChat();
    }
    if (target.id === "context") target.scrollTop = 0;
  });

  document.addEventListener("htmx:afterSettle", (event) => {
    const target = event.detail && event.detail.target;
    if (target && target.id === "chat-stream") scrollChat();
  });

  document.addEventListener("DOMContentLoaded", () => {
    bindComposer(document);
    bindDialogGroups(document);
    observeToasts();
    scrollChat();
  });
})();
