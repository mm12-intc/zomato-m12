// Bangalore Restaurant Finder: the page behind public/index.html.
//
// Talks to the API in src/restaurant_recs/web/api.py:
//   GET  /api/options     fills the form
//   POST /api/recommend   runs a search
//
// Restaurant names, reviews and the model's text are untrusted. They only ever reach
// the page through textContent (the el() helper below), never innerHTML (E4.20, E4.21).

"use strict";

(() => {
  const REQUEST_TIMEOUT_MS = 100_000; // above the function's maxDuration of 90 s
  const ACCESS_KEY = "restaurant-finder-access-code";

  const $ = (id) => document.getElementById(id);
  const form = $("preferences");
  const locationInput = $("location");
  const moreInput = $("more-cuisines");
  const extrasInput = $("extras");
  const minRating = $("min-rating");
  const topN = $("top-n");
  const submitButton = $("submit");
  const errorBox = $("error");
  const welcome = $("welcome");
  const results = $("results");
  const loading = $("loading");
  const accessField = $("access-field");
  const accessInput = $("access-code");

  const state = {
    options: null,
    featured: [], // featured cuisines, in the order the chips show
    picked: new Set(), // featured cuisines that are switched on
    more: [], // other cuisines, in the order they were added
  };

  // ------------------------------------------------------------------ helpers

  /** Make an element. `text` is set with textContent; children may be nodes or strings. */
  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value === true ? "" : String(value));
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child); // strings become text nodes, never HTML
    }
    return node;
  }

  const icon = (name, extra = "") =>
    el("span", { class: `icon ${extra}`.trim(), "aria-hidden": "true", text: name });

  const formatCount = (n) => Number(n).toLocaleString("en-IN");

  function announce(message) {
    $("form-status").textContent = message;
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function hideError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  // ------------------------------------------------------------------ combobox

  /** A text box with a filtered list below it (the design's searchable dropdown). */
  function combobox({ input, list, toggle, options, onPick, maxItems = 200 }) {
    let items = [];
    let active = -1;

    function render() {
      const query = input.value.trim().toLowerCase();
      items = options().filter((o) => !query || o.toLowerCase().includes(query));
      items = items.slice(0, maxItems);
      const nodes = items.map((option, i) =>
        el("li", {
          id: `${list.id}-${i}`,
          role: "option",
          class: i === active ? "active" : null,
          "aria-selected": i === active ? "true" : "false",
          text: option,
        }),
      );
      if (!nodes.length) nodes.push(el("li", { class: "empty", text: "No matches" }));
      list.replaceChildren(...nodes);
    }

    function open() {
      render();
      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
    }

    function close() {
      list.hidden = true;
      active = -1;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
    }

    function move(step) {
      if (list.hidden) open();
      if (!items.length) return;
      active = (active + step + items.length) % items.length;
      render();
      const option = $(`${list.id}-${active}`);
      input.setAttribute("aria-activedescendant", option.id);
      option.scrollIntoView({ block: "nearest" });
    }

    function pick(value) {
      onPick(value);
      close();
    }

    input.addEventListener("focus", open);
    input.addEventListener("input", () => {
      active = -1;
      open();
    });
    input.addEventListener("blur", close);
    input.addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        move(1);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        move(-1);
      } else if (event.key === "Escape") {
        close();
      } else if (event.key === "Enter" && !list.hidden) {
        const exact = items.find((o) => o.toLowerCase() === input.value.trim().toLowerCase());
        const choice = active >= 0 ? items[active] : exact || (items.length === 1 ? items[0] : null);
        if (choice) {
          event.preventDefault();
          pick(choice);
        }
      }
    });
    // Keep focus in the box while clicking the list or the arrow.
    list.addEventListener("mousedown", (event) => event.preventDefault());
    toggle.addEventListener("mousedown", (event) => event.preventDefault());
    list.addEventListener("click", (event) => {
      const option = event.target.closest('li[role="option"]');
      if (option) pick(option.textContent);
    });
    toggle.addEventListener("click", () => {
      if (list.hidden) {
        input.focus();
        open();
      } else {
        close();
      }
    });
    return { close };
  }

  // ------------------------------------------------------------------ cuisines

  function updateCuisineStatus() {
    const count = state.picked.size + state.more.length;
    $("cuisine-status").textContent = count ? `${count} selected` : "Any cuisine";
  }

  function renderChips() {
    const chips = state.featured.map((name) => {
      const chip = el("button", {
        type: "button",
        class: "chip",
        "aria-pressed": state.picked.has(name) ? "true" : "false",
        text: name,
      });
      chip.addEventListener("click", () => {
        if (state.picked.has(name)) state.picked.delete(name);
        else state.picked.add(name);
        renderChips();
      });
      return chip;
    });
    $("cuisine-chips").replaceChildren(...chips);
    updateCuisineStatus();
  }

  function renderTags() {
    const tags = state.more.map((name) => {
      const remove = el("button", { type: "button", "aria-label": `Remove ${name}` }, icon("close"));
      remove.addEventListener("click", () => {
        state.more = state.more.filter((c) => c !== name);
        renderTags();
        moreInput.focus();
      });
      return el("li", { class: "tag" }, el("span", { text: name }), remove);
    });
    $("more-tags").replaceChildren(...tags);
    updateCuisineStatus();
  }

  /** Switch a cuisine on: its chip if it has one, else add it to "More cuisines". */
  function addCuisine(name) {
    if (state.featured.includes(name)) {
      state.picked.add(name);
      renderChips();
    } else if (state.options.cuisines.includes(name) && !state.more.includes(name)) {
      state.more.push(name);
      renderTags();
    }
  }

  function chosenCuisines() {
    return [...state.featured.filter((c) => state.picked.has(c)), ...state.more];
  }

  // ------------------------------------------------------------------ form setup

  function renderBudgets(budgets) {
    const options = budgets.map((budget, i) => {
      // "Low (up to ₹300)" -> "Low" and a muted "(up to ₹300)", as in the design.
      const at = budget.label.indexOf(" (");
      const name = at === -1 ? budget.label : budget.label.slice(0, at);
      const detail = at === -1 ? null : budget.label.slice(at + 1);
      return el(
        "label",
        { class: "budget-option" },
        el("input", {
          type: "radio",
          name: "budget",
          value: budget.value ?? "",
          checked: i === 0,
        }),
        el("span", {}, name, detail ? " " : null, detail ? el("span", { class: "detail", text: detail }) : null),
      );
    });
    $("budget-options").replaceChildren(...options);
  }

  function setupSliders(topNOptions) {
    topN.min = String(topNOptions.min);
    topN.max = String(topNOptions.max);
    topN.value = String(topNOptions.default);
    const showRating = () => {
      $("min-rating-value").textContent = Number(minRating.value).toFixed(1);
    };
    const showTopN = () => {
      $("top-n-value").textContent = topN.value;
    };
    minRating.addEventListener("input", showRating);
    topN.addEventListener("input", showTopN);
    showRating();
    showTopN();
  }

  function setupExtras(maxChars) {
    extrasInput.maxLength = maxChars;
    const show = () => {
      $("extras-count").textContent = `${extrasInput.value.length} / ${maxChars}`;
    };
    extrasInput.addEventListener("input", show);
    show();
    return show;
  }

  function setupTiles(showExtrasCount) {
    for (const tile of document.querySelectorAll(".tile")) {
      tile.addEventListener("click", () => {
        // A tile fills the form; it doesn't search (a location is still needed).
        const { cuisine, extras } = tile.dataset;
        addCuisine(cuisine);
        if (extras && !extrasInput.value.trim()) {
          extrasInput.value = extras;
          showExtrasCount();
        }
        announce(`Added ${cuisine} to your cuisines. Choose a location, then get recommendations.`);
        if (window.matchMedia("(max-width: 768px)").matches) {
          form.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    }
  }

  function setupAccess(required) {
    accessField.hidden = !required;
    accessInput.value = sessionStorage.getItem(ACCESS_KEY) || "";
  }

  async function loadOptions() {
    const response = await fetch("/api/options");
    if (!response.ok) throw new Error(`options: HTTP ${response.status}`);
    const options = await response.json();
    state.options = options;
    state.featured = options.featured_cuisines;

    const count = formatCount(options.restaurant_count);
    $("intro-text").textContent = `Filter ${count} Bangalore spots, then let AI rank your top picks.`;
    $("welcome-body").textContent =
      `Choose a neighbourhood and your preferences on the left. We search ${count} restaurants, ` +
      "and an AI picks and explains the best matches.";

    renderBudgets(options.budgets);
    renderChips();
    renderTags();
    setupSliders(options.top_n);
    setupTiles(setupExtras(options.max_extras_chars));
    setupAccess(options.access_code_required);

    combobox({
      input: locationInput,
      list: $("location-list"),
      toggle: $("location-toggle"),
      options: () => options.locations,
      onPick: (value) => {
        locationInput.value = value;
      },
    });
    combobox({
      input: moreInput,
      list: $("more-list"),
      toggle: $("more-toggle"),
      options: () =>
        options.cuisines.filter((c) => !state.featured.includes(c) && !state.more.includes(c)),
      onPick: (value) => {
        addCuisine(value);
        moreInput.value = "";
      },
    });
  }

  // ------------------------------------------------------------------ search

  function readForm() {
    const typed = locationInput.value.trim();
    const known = state.options.locations.find((l) => l.toLowerCase() === typed.toLowerCase());
    const budget = form.querySelector('input[name="budget"]:checked')?.value || null;
    return {
      location: known || typed,
      budget,
      cuisines: chosenCuisines(),
      min_rating: Number(minRating.value),
      extras: extrasInput.value.trim(),
      top_n: Number(topN.value),
    };
  }

  function setBusy(busy) {
    submitButton.disabled = busy;
    submitButton.textContent = busy ? "Finding restaurants…" : "Get recommendations";
    loading.hidden = !busy;
    if (busy) {
      welcome.hidden = true;
      results.hidden = true;
    }
    form.setAttribute("aria-busy", busy ? "true" : "false");
  }

  function showWelcome() {
    results.hidden = true;
    results.replaceChildren();
    welcome.hidden = false;
  }

  async function search(event) {
    event.preventDefault();
    hideError();
    const body = readForm();
    if (!body.location) {
      // E4.01: say so inline, no request.
      showError("Please choose a location.");
      locationInput.focus();
      return;
    }

    const headers = { "Content-Type": "application/json" };
    if (state.options.access_code_required) {
      const code = accessInput.value.trim();
      sessionStorage.setItem(ACCESS_KEY, code);
      headers["X-Access-Code"] = code;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    setBusy(true);
    try {
      const response = await fetch("/api/recommend", {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal: controller.signal,
      });
      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null; // e.g. Vercel's own timeout page
      }
      if (!response.ok || !data || data.error) {
        if (response.status === 401) {
          accessField.hidden = false;
          accessInput.focus();
        }
        const fallback =
          response.status === 504
            ? "The search took too long. Please try again."
            : "Something went wrong. Please try again.";
        showError(data?.error || fallback);
        showWelcome(); // old results would look like answers to the new form
        return;
      }
      renderResults(data);
    } catch (error) {
      showError(
        error.name === "AbortError"
          ? "The search took too long. Please try again."
          : "Couldn't reach the server. Check your connection and try again.",
      );
      showWelcome();
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------ results

  function card(rec) {
    const name = el("h3", { class: "card-name" }, el("span", { class: "card-rank", text: `#${rec.rank}` }), rec.name);
    const main = el(
      "div",
      { class: "card-main" },
      name,
      rec.also_worth_considering ? el("p", { class: "caption", text: "Also worth considering" }) : null,
      el("p", { text: rec.cuisines }),
      el("p", { class: "caption", text: rec.details }),
    );
    const side = el(
      "div",
      { class: "card-side" },
      el("p", { class: rec.rated ? "rating" : "rating unrated", text: rec.rating }),
      el("p", { class: "cost", text: rec.cost }),
    );
    const why = el(
      "p",
      { class: "why" },
      rec.source === "llm" ? icon("auto_awesome") : null,
      el("span", {}, el("strong", { text: `${rec.explanation_label}: ` }), rec.explanation),
    );
    const note = rec.caveats
      ? el("p", { class: "note" }, icon("info"), el("span", {}, el("em", { text: "Note: " }), rec.caveats))
      : null;
    return el("article", { class: "card" }, el("div", { class: "card-top" }, main, side), why, note);
  }

  function bulletList(items) {
    return el("ul", {}, items.map((item) => el("li", { text: item })));
  }

  function howWePicked(how, relaxations) {
    const rows = how.filters.map((f) => el("li", {}, el("strong", { text: `${f.label}: ` }), f.value));
    rows.push(
      el("li", {}, el("strong", { text: "Restaurants matching your filters: " }), formatCount(how.candidate_count)),
      el("li", {}, el("strong", { text: "Shortlist given to the AI: " }), String(how.candidates_sent)),
    );
    return el(
      "details",
      { class: "how" },
      el("summary", { text: "How we picked these" }),
      el(
        "div",
        { class: "how-body" },
        el("ul", {}, rows),
        relaxations.length ? el("p", {}, el("strong", { text: "Filters we loosened:" })) : null,
        relaxations.length ? bulletList(relaxations) : null,
        el("p", { class: "caption", text: how.ranking }),
      ),
    );
  }

  function tryAgainButton() {
    const button = el("button", {
      type: "button",
      class: "button-secondary",
      text: "Try again with different preferences",
    });
    button.addEventListener("click", () => {
      showWelcome();
      locationInput.focus();
    });
    return button;
  }

  function renderResults(data) {
    const heading = el("h2", {
      class: "headline-md",
      tabindex: "-1",
      text: `Restaurants for you in ${data.location}`,
    });
    const parts = [heading];
    const recs = data.recommendations;

    if (!recs.length) {
      // E4.16: nothing matched, even after loosening.
      const tried = data.relaxations.length ? [el("p", { text: "We tried:" }), bulletList(data.relaxations)] : [];
      parts.push(
        el("div", { class: "alert alert-warning" }, "No restaurants match these preferences, even after loosening the filters."),
        ...tried,
        el("p", { text: `You could ${data.loosen_suggestions.join(", or ")}.` }),
      );
    } else {
      if (data.notice) parts.push(el("div", { class: "alert alert-warning", text: data.notice }));
      if (data.summary) {
        parts.push(el("p", { class: "summary" }, icon("auto_awesome"), el("span", { text: data.summary })));
      }
      if (data.relaxations.length) {
        parts.push(
          el(
            "div",
            { class: "alert alert-info" },
            "We couldn't find enough exact matches, so we also:",
            bulletList(data.relaxations),
          ),
        );
      }
      if (recs.length < data.top_n) {
        parts.push(el("p", { class: "caption", text: `Only ${recs.length} ${recs.length === 1 ? "match" : "matches"} found.` }));
      }
      parts.push(...recs.map(card));
    }
    parts.push(howWePicked(data.how_we_picked, data.relaxations), tryAgainButton());

    results.replaceChildren(...parts);
    welcome.hidden = true;
    results.hidden = false;
    heading.focus({ preventScroll: true });
    if (window.matchMedia("(max-width: 768px)").matches) {
      heading.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      window.scrollTo({ top: 0 });
    }
  }

  // ------------------------------------------------------------------ start

  form.addEventListener("submit", search);
  loadOptions().catch((error) => {
    console.error(error);
    submitButton.disabled = true;
    showError("Couldn't load the restaurant list. Reload the page to try again.");
  });
})();
