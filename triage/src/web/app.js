"use strict";

/*
  AI Health Helper: the page.

  This file draws what the SERVER tells it to draw. It decides nothing medical:
    - the patient types text            -> POST /api/message
    - the patient fills the intake form -> POST /api/intake
    - the server answers with a "view": a question, the intake form, or the final screen.

  Security rules kept everywhere in this file:
    - text coming from the patient or the server is only ever inserted with
      textContent (never as HTML), so nothing typed can run as code;
    - no cookies, no localStorage: nothing is kept in the browser;
    - the only link we create is tel:NNN, and only if it matches a strict pattern.
*/

(() => {
  const MAX_CHARS = 1000;
  const CALL_PATTERN = /^tel:\d{2,4}$/;
  const CONDITIONS = [
    "diabetes", "high_blood_pressure", "heart_disease",
    "lung_disease", "kidney_disease", "blood_thinners",
  ];

  const $ = (id) => document.getElementById(id);
  const chat = $("chat");
  const actions = $("actions");
  const composer = $("composer");
  const input = $("input");
  const sendBtn = $("send-btn");
  const langSelect = $("lang-select");
  const newBtn = $("new-btn");

  const app = {
    sessionId: null,
    forced: null,          // a language chosen by hand in the selector (null = automatic)
    hint: guessLanguage(), // the browser's language, used until the patient's own is detected
    lang: "en",            // the language of the interface strings currently shown
    ui: {},
    llm: "demo",
    busy: false,
    finished: false,
    expecting: "first",    // "first" message, or an "answer"
    retry: null,           // the last request, kept so "Try again" can repeat it
  };

  let typingNode = null;

  // ---------------------------------------------------------------- helpers

  function guessLanguage() {
    const code = (navigator.language || "fr").toLowerCase();
    if (code.startsWith("ar")) return "ar";
    if (code.startsWith("en")) return "en";
    return "fr";
  }

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  const t = (key) => app.ui[key] || key;

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    let data = null;
    try {
      data = await response.json();
    } catch (ignored) {
      data = null;                              // 204, or no JSON body
    }
    if (!response.ok) {
      const error = new Error("http " + response.status);
      error.status = response.status;
      error.detail = data && data.detail;
      throw error;
    }
    return data;
  }

  function scrollDown(node) {
    if (node && typeof node.scrollIntoView === "function") {
      node.scrollIntoView({ block: "end", behavior: "smooth" });
    }
  }

  // ---------------------------------------------------------- interface text

  async function loadUi(lang) {
    const data = await api("/api/ui?lang=" + encodeURIComponent(lang));
    app.ui = data.strings;
    app.lang = data.lang;
    app.llm = data.llm;
    document.documentElement.lang = data.lang === "darija" ? "ar-TN" : data.lang;
    document.documentElement.dir = data.dir;
    applyStaticTexts();
  }

  function applyStaticTexts() {
    document.title = t("app_title");
    $("app-title").textContent = t("app_title");
    $("tagline").textContent = t("tagline");
    $("banner").textContent = t("banner");
    $("lang-label").textContent = t("language");
    langSelect.options[0].textContent = t("lang_auto");
    newBtn.textContent = t("new_conversation");
    sendBtn.textContent = t("send");
    $("privacy").textContent = t("privacy_local") + (app.llm === "groq" ? " " + t("privacy_llm") : "");
    setPlaceholder();
  }

  function setPlaceholder() {
    input.placeholder = t(app.expecting === "first" ? "placeholder_first" : "placeholder_answer");
    composer.querySelector("label").textContent = input.placeholder;     // the hidden label read by screen readers
  }

  // ---------------------------------------------------------------- the chat

  function addBubble(role, text) {
    const row = make("div", "bubble " + role);
    row.append(make("span", "who", t(role === "user" ? "you" : "assistant")), make("p", "text", text));
    chat.append(row);
    scrollDown(row);
    return row;
  }

  function setBusy(flag) {
    app.busy = flag;
    sendBtn.disabled = flag;
    input.disabled = flag;
    for (const control of actions.querySelectorAll("button, input, select")) control.disabled = flag;
    if (flag) {
      typingNode = addBubble("bot", t("typing"));
      typingNode.classList.add("typing");
      typingNode.setAttribute("aria-busy", "true");
    } else if (typingNode) {
      typingNode.remove();
      typingNode = null;
    }
  }

  async function send(path, body) {
    app.retry = { path, body };
    setBusy(true);
    let view;
    try {
      view = await api(path, { method: "POST", body: JSON.stringify(body) });
    } catch (error) {
      setBusy(false);
      handleError(error);
      return;
    }
    app.retry = null;
    setBusy(false);
    await showView(view);
  }

  function submitMessage(text, shown) {
    if (app.busy || app.finished) return;
    addBubble("user", shown === undefined ? text : shown);
    send("/api/message", { session_id: app.sessionId, message: text, lang: app.forced, hint: app.hint });
  }

  function handleError(error) {
    actions.replaceChildren();
    if (error.status === 404 && error.detail === "session_expired") {
      addBubble("bot", t("error_expired"));
      resetSession();
      return;
    }
    if (error.status === undefined) {
      addBubble("bot", t("error_network"));
      const again = make("button", "primary", t("retry"));
      again.type = "button";
      again.addEventListener("click", () => {
        if (app.busy || !app.retry) return;
        send(app.retry.path, app.retry.body);
      });
      actions.append(again);
      return;
    }
    addBubble("bot", t("error_generic"));
    composer.hidden = false;
  }

  function resetSession() {
    app.sessionId = null;
    app.expecting = "first";
    app.retry = null;
    composer.hidden = false;
    setPlaceholder();
  }

  // -------------------------------------------------------------- the screens

  async function showView(view) {
    app.sessionId = view.session_id;
    if (!app.forced && view.language !== app.lang) await loadUi(view.language);
    actions.replaceChildren();

    if (view.action === "ask_question") {
      app.expecting = "answer";
      setPlaceholder();
      addBubble("bot", view.question.text);
      if (view.question.kind === "yes_no") showQuickReplies();
      composer.hidden = false;
      input.focus();
    } else if (view.action === "ask_intake") {
      composer.hidden = true;
      actions.append(buildIntakeForm());
      const first = actions.querySelector("input");
      if (first) first.focus();
    } else if (view.action === "show_result") {
      app.finished = true;
      composer.hidden = true;
      chat.append(renderResult(view.result));
      actions.append(make("p", "hint", t("finished")), startAgainButton());
      scrollDown(chat.lastElementChild);
    }

    if (view.debug) {
      const box = make("details", "debug");
      box.append(make("summary", null, "debug"), make("pre", null, JSON.stringify(view.debug, null, 2)));
      chat.append(box);
    }
  }

  function startAgainButton() {
    const button = make("button", "primary", t("new_conversation"));
    button.type = "button";
    button.addEventListener("click", newConversation);
    return button;
  }

  function showQuickReplies() {
    const row = make("div", "quick");
    for (const [label, word] of [["yes", "yes_word"], ["no", "no_word"], ["unsure", "unsure_word"]]) {
      const button = make("button", "quick-btn", t(label));
      button.type = "button";
      button.addEventListener("click", () => submitMessage(t(word), t(label)));
      row.append(button);
    }
    actions.append(row, make("p", "hint", t("or_describe")));
  }

  function renderResult(result) {
    const card = make("article", "result level-" + String(result.level).toLowerCase());
    card.setAttribute("role", "region");
    card.setAttribute("aria-label", result.title);

    const head = make("header", "result-head");
    head.append(make("span", "badge", result.level_label), make("h2", null, result.title));
    card.append(head);

    if (result.call && CALL_PATTERN.test(result.call)) {
      const call = make("a", "call", t("call_190"));
      call.href = result.call;
      card.append(call, make("p", "hint", t("call_hint")));
    }

    for (const section of result.sections) {
      const block = make("section", "block");
      block.append(make("h3", null, section.heading));
      const list = make(section.numbered ? "ol" : "ul");
      for (const line of section.lines) {
        list.append(make("li", section.quoted ? "quote" : null, section.quoted ? "\u201c" + line + "\u201d" : line));
      }
      block.append(list);
      card.append(block);
    }
    card.append(make("p", "disclaimer", result.disclaimer));
    return card;
  }

  // ------------------------------------------------------------- intake form

  function choice(type, name, value, label, checked) {
    const row = make("label", "choice");
    const box = make("input");
    box.type = type;
    box.name = name;
    box.value = value;
    box.checked = Boolean(checked);
    row.append(box, make("span", null, label));
    return row;
  }

  function buildIntakeForm() {
    const form = make("form", "intake");
    form.noValidate = false;
    form.append(make("h2", null, t("intake_title")), make("p", "hint", t("intake_intro")));

    // age
    const ageField = make("div", "field");
    const ageLabel = make("label", null, t("age_label"));
    ageLabel.htmlFor = "age";
    const age = make("input");
    age.id = "age";
    age.type = "number";
    age.min = "0";
    age.max = "120";
    age.step = "1";
    age.inputMode = "numeric";
    ageField.append(ageLabel, age, make("small", "hint", t("age_hint")));
    form.append(ageField);

    // sex
    const sex = make("fieldset");
    sex.append(make("legend", null, t("sex_label")));
    sex.append(choice("radio", "sex", "unknown", t("sex_unknown"), true));
    sex.append(choice("radio", "sex", "female", t("sex_female")));
    sex.append(choice("radio", "sex", "male", t("sex_male")));
    form.append(sex);

    // chronic conditions: unknown / none / some of these
    const conditions = make("fieldset");
    conditions.append(make("legend", null, t("conditions_label")));
    conditions.append(choice("radio", "cmode", "unknown", t("cond_unknown"), true));
    conditions.append(choice("radio", "cmode", "none", t("cond_none")));
    conditions.append(choice("radio", "cmode", "some", t("cond_some")));
    const list = make("div", "conds");
    list.hidden = true;
    for (const name of CONDITIONS) list.append(choice("checkbox", "cond-" + name, name, t("cond_" + name)));
    const other = make("input");
    other.type = "text";
    other.name = "other";
    other.maxLength = 200;
    other.placeholder = t("cond_other");
    other.setAttribute("aria-label", t("cond_other"));
    list.append(other);
    conditions.append(list);
    form.append(conditions);

    for (const radio of conditions.querySelectorAll('input[name="cmode"]')) {
      radio.addEventListener("change", () => {
        list.hidden = form.querySelector('input[name="cmode"]:checked').value !== "some";
      });
    }

    const submit = make("button", "primary", t("intake_submit"));
    submit.type = "submit";
    form.append(submit);

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (app.busy) return;

      let ageValue = null;
      if (age.value.trim() !== "") {
        ageValue = Number.parseInt(age.value, 10);
        if (!(ageValue >= 0 && ageValue <= 120)) {
          age.focus();
          return;
        }
      }
      const mode = form.querySelector('input[name="cmode"]:checked').value;
      let chosen = null;
      let otherText = null;
      if (mode === "none") chosen = [];
      if (mode === "some") {
        chosen = CONDITIONS.filter((name) => form.querySelector('input[name="cond-' + name + '"]').checked);
        otherText = other.value.trim() || null;
      }
      send("/api/intake", {
        session_id: app.sessionId,
        age: ageValue,
        sex: form.querySelector('input[name="sex"]:checked').value,
        chronic_conditions: chosen,
        other_conditions_text: otherText,
        lang: app.forced,
        hint: app.hint,
      });
    });
    return form;
  }

  // ------------------------------------------------------------ conversations

  async function newConversation() {
    if (app.sessionId) {
      fetch("/api/session/" + encodeURIComponent(app.sessionId), { method: "DELETE" }).catch(() => {});
    }
    app.sessionId = null;
    app.finished = false;
    app.expecting = "first";
    app.retry = null;
    chat.replaceChildren();
    actions.replaceChildren();
    composer.hidden = false;
    input.value = "";
    setBusy(false);
    setPlaceholder();
    addBubble("bot", t("welcome"));
    input.focus();
  }

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || app.busy || app.finished) return;
    if (text.length > MAX_CHARS) {
      addBubble("bot", t("error_too_long"));
      return;
    }
    input.value = "";
    submitMessage(text);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      composer.dispatchEvent(new Event("submit", { cancelable: true, bubbles: true }));
    }
  });

  langSelect.addEventListener("change", async () => {
    app.forced = langSelect.value === "auto" ? null : langSelect.value;
    try {
      await loadUi(app.forced || app.lang);
    } catch (error) {
      handleError(error);
    }
  });

  newBtn.addEventListener("click", newConversation);

  (async function start() {
    try {
      await loadUi(app.hint);
    } catch (error) {
      app.ui = {};
      addBubble("bot", "Could not load the page. / Impossible de charger la page.");
      return;
    }
    addBubble("bot", t("welcome"));
    input.focus();
  })();
})();
