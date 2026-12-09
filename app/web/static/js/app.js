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

  function scrollChat() {
    const stream = chat();
    if (stream) stream.scrollTop = stream.scrollHeight;
  }

  function autogrow(el) {
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }

  function toast(node) {
    if (!node) return;
    setTimeout(() => {
      node.classList.add("leaving");
      setTimeout(() => node.remove(), 200);
    }, 4200);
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
        const field = input.closest(".composer-field");
        const label = field ? field.querySelector("[data-file-name]") : null;
        if (!label) return;
        const file = input.files && input.files[0];
        label.textContent = file ? file.name : "PDF не выбран";
        label.classList.toggle("has-file", Boolean(file));
      });
    });
  }

  function closeModal() {
    const modal = document.getElementById("modal-root");
    if (modal) modal.innerHTML = "";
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
    const label = form.querySelector("[data-file-name]");
    if (label) {
      label.textContent = "PDF не выбран";
      label.classList.remove("has-file");
    }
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
    target.querySelectorAll(".toast").forEach(toast);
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
    document.querySelectorAll(".toast").forEach(toast);
  });
})();
