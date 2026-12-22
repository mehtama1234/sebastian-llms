/* CSP-safe client interactions for Signal Desk Portal:
 *  - Light/Dark theme toggle
 *  - Everyday Words vs Technical Deep Dive reading-level toggle
 *  - Explorer & Vocabulary live client-side filter
 *  - 16:9 Slide Deck keyboard & button navigation + print PDF
 *  - Interactive Zero-GPU Mechanism Playground (SVG attribute updates, zero inline style)
 *  - Progressive Backend API actions (live search, bookmarks, community submissions)
 */
(function () {
  var root = document.documentElement;

  /* 1. Theme toggle */
  var savedTheme = null;
  try {
    savedTheme = localStorage.getItem("rs-portal-theme");
  } catch (e) {}
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  }
  var themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      themeBtn.setAttribute("aria-pressed", next === "dark" ? "true" : "false");
      try {
        localStorage.setItem("rs-portal-theme", next);
      } catch (e) {}
    });
  }

  /* 2. Reading-level toggle (plain vs technical) */
  var modeButtons = document.querySelectorAll("[data-set-reading-mode]");
  function setReadingMode(mode) {
    root.setAttribute("data-reading-mode", mode);
    for (var i = 0; i < modeButtons.length; i++) {
      var b = modeButtons[i];
      var isAct = b.getAttribute("data-set-reading-mode") === mode;
      b.classList.toggle("active", isAct);
      b.setAttribute("aria-pressed", isAct ? "true" : "false");
    }
    try {
      localStorage.setItem("rs-reading-mode", mode);
    } catch (e) {}
  }
  if (modeButtons.length) {
    var savedMode = "technical";
    try {
      var m = localStorage.getItem("rs-reading-mode");
      if (m === "plain" || m === "technical") savedMode = m;
    } catch (e) {}
    setReadingMode(savedMode);
    for (var mb = 0; mb < modeButtons.length; mb++) {
      modeButtons[mb].addEventListener("click", function () {
        setReadingMode(this.getAttribute("data-set-reading-mode"));
      });
    }
  }

  /* 3. Explorer & Vocabulary client-side filter */
  var search = document.getElementById("explorer-search");
  var domainSelect = document.getElementById("explorer-domain");
  var countEl = document.getElementById("explorer-count");
  var rows = document.querySelectorAll("tr[data-domain]");

  function applyFilter() {
    if (!rows.length) return;
    var q = search ? search.value.trim().toLowerCase() : "";
    var dom = domainSelect ? domainSelect.value : "all";
    var shown = 0;
    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      var matchDom = dom === "all" || row.getAttribute("data-domain") === dom;
      var text = (row.textContent || "").toLowerCase();
      var matchQ = !q || text.indexOf(q) !== -1;
      if (matchDom && matchQ) {
        row.classList.remove("hidden-row");
        shown++;
      } else {
        row.classList.add("hidden-row");
      }
    }
    if (countEl) {
      countEl.textContent = "Showing " + shown + " of " + rows.length + " items";
    }
  }
  if (search) search.addEventListener("input", applyFilter);
  if (domainSelect) domainSelect.addEventListener("change", applyFilter);

  /* 4. 16:9 Slide Deck controller */
  var deckStage = document.getElementById("deck-stage");
  if (deckStage) {
    var slides = deckStage.querySelectorAll(".slide-card");
    var idx = 0;
    var overview = true;
    var counter = document.getElementById("deck-counter");
    var prevBtn = document.getElementById("deck-prev");
    var nextBtn = document.getElementById("deck-next");
    var viewBtn = document.getElementById("deck-view-toggle");
    var printBtn = document.getElementById("deck-print");

    function renderSlides() {
      deckStage.classList.toggle("deck-overview", overview);
      for (var i = 0; i < slides.length; i++) {
        if (overview || i === idx) {
          slides[i].classList.remove("slide-hidden");
        } else {
          slides[i].classList.add("slide-hidden");
        }
      }
      if (counter) {
        counter.textContent = overview
          ? "All " + slides.length + " slides (overview)"
          : "Slide " + (idx + 1) + " of " + slides.length;
      }
      if (viewBtn) {
        viewBtn.textContent = overview ? "Present Single Slide" : "Show All Slides";
      }
    }

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        overview = false;
        idx = (idx - 1 + slides.length) % slides.length;
        renderSlides();
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        overview = false;
        idx = (idx + 1) % slides.length;
        renderSlides();
      });
    }
    if (viewBtn) {
      viewBtn.addEventListener("click", function () {
        overview = !overview;
        renderSlides();
      });
    }
    if (printBtn) {
      printBtn.addEventListener("click", function () {
        window.print();
      });
    }
    document.addEventListener("keydown", function (e) {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.key === "ArrowRight") {
        overview = false;
        idx = (idx + 1) % slides.length;
        renderSlides();
      } else if (e.key === "ArrowLeft") {
        overview = false;
        idx = (idx - 1 + slides.length) % slides.length;
        renderSlides();
      } else if (e.key === "o" || e.key === "O") {
        overview = !overview;
        renderSlides();
      }
    });
    renderSlides();
  }

  /* 5. Print buttons on Whitepaper pages */
  var printWpBtn = document.getElementById("wp-print-btn");
  if (printWpBtn) {
    printWpBtn.addEventListener("click", function () {
      window.print();
    });
  }

  /* 6. Interactive Zero-GPU Mechanism Playground (Agent Multi-Step Compounding Calculator) */
  var pgSteps = document.getElementById("pg-steps");
  var pgAcc = document.getElementById("pg-acc");
  var pgCatch = document.getElementById("pg-catch");
  if (pgSteps && pgAcc && pgCatch) {
    function updatePlayground() {
      var steps = parseInt(pgSteps.value, 10);
      var pStep = parseInt(pgAcc.value, 10) / 100.0;
      var pCatch = parseInt(pgCatch.value, 10) / 100.0;

      // Unverified open-loop probability: p^steps
      var openProb = Math.pow(pStep, steps);
      // With step-level deterministic check catching pCatch of failures and allowing 2 retries:
      var err = 1.0 - pStep;
      var uncaught = err * (1.0 - pCatch);
      var retryFail = err * pCatch * Math.pow(err, 2);
      var checkedStep = Math.max(0.0, 1.0 - uncaught - retryFail);
      var closedProb = Math.pow(checkedStep, steps);

      var openPct = (openProb * 100).toFixed(1);
      var closedPct = (closedProb * 100).toFixed(1);

      var elStepsVal = document.getElementById("pg-steps-val");
      var elAccVal = document.getElementById("pg-acc-val");
      var elCatchVal = document.getElementById("pg-catch-val");
      var elOpenTxt = document.getElementById("pg-open-txt");
      var elClosedTxt = document.getElementById("pg-closed-txt");
      var elOpenBar = document.getElementById("pg-open-bar");
      var elClosedBar = document.getElementById("pg-closed-bar");

      if (elStepsVal) elStepsVal.textContent = String(steps);
      if (elAccVal) elAccVal.textContent = Math.round(pStep * 100) + "%";
      if (elCatchVal) elCatchVal.textContent = Math.round(pCatch * 100) + "%";
      if (elOpenTxt) elOpenTxt.textContent = "Unverified open-loop: " + openPct + "%";
      if (elClosedTxt) elClosedTxt.textContent = "With step checks + retries: " + closedPct + "%";
      if (elOpenBar) elOpenBar.setAttribute("width", String(Math.max(6, Math.round(240 * openProb))));
      if (elClosedBar) elClosedBar.setAttribute("width", String(Math.max(6, Math.round(240 * closedProb))));
    }
    pgSteps.addEventListener("input", updatePlayground);
    pgAcc.addEventListener("input", updatePlayground);
    pgCatch.addEventListener("input", updatePlayground);
    updatePlayground();
  }

  /* 7. Progressive Backend API actions (triggered on user click, zero static 404 console errors) */
  var apiSearchForm = document.getElementById("api-search-form");
  if (apiSearchForm) {
    apiSearchForm.addEventListener("submit", function (e) {
      e.preventDefault();
      var qInput = document.getElementById("api-search-input");
      var out = document.getElementById("api-search-results");
      var status = document.getElementById("api-search-status");
      var q = qInput ? qInput.value.trim() : "";
      if (!q) return;
      if (status) status.textContent = "Searching live backend...";
      fetch("/api/v1/search?q=" + encodeURIComponent(q))
        .then(function (r) {
          if (!r.ok) throw new Error("Backend not running (static preview mode)");
          return r.json();
        })
        .then(function (data) {
          if (status) status.textContent = "Found " + data.count + " live matches for '" + data.query + "'";
          if (!out) return;
          out.innerHTML = "";
          for (var i = 0; i < data.results.length; i++) {
            var item = data.results[i];
            var li = document.createElement("li");
            var a = document.createElement("a");
            a.href = item.url;
            a.textContent = "[" + item.type + "] " + item.title;
            var p = document.createElement("p");
            p.className = "domain-meta";
            p.textContent = item.snippet;
            li.appendChild(a);
            li.appendChild(p);
            out.appendChild(li);
          }
        })
        .catch(function () {
          if (status) status.textContent = "Static preview mode: run 'python3 -m src.research_signals.api_server' for live API search.";
        });
    });
  }

  var bookmarkBtn = document.getElementById("wp-bookmark-btn");
  if (bookmarkBtn) {
    bookmarkBtn.addEventListener("click", function () {
      var itemId = bookmarkBtn.getAttribute("data-item-id");
      var title = bookmarkBtn.getAttribute("data-item-title");
      var url = bookmarkBtn.getAttribute("data-item-url");
      var status = document.getElementById("wp-bookmark-status");
      fetch("/api/v1/bookmarks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "add", item_id: itemId, title: title, url: url }),
      })
        .then(function (r) {
          if (!r.ok) throw new Error("offline");
          return r.json();
        })
        .then(function () {
          if (status) status.textContent = "Saved to backend SQLite bookmarks.";
        })
        .catch(function () {
          if (status) status.textContent = "Static mode: start api_server.py to persist bookmarks.";
        });
    });
  }

  var commForm = document.getElementById("community-submit-form");
  if (commForm) {
    commForm.addEventListener("submit", function (e) {
      e.preventDefault();
      var status = document.getElementById("community-submit-status");
      var payload = {
        kind: (document.getElementById("comm-kind") || {}).value || "paper_proposal",
        domain_id: (document.getElementById("comm-domain") || {}).value || "general",
        title: (document.getElementById("comm-title") || {}).value || "",
        body: (document.getElementById("comm-body") || {}).value || "",
        source_url: (document.getElementById("comm-url") || {}).value || "",
      };
      fetch("/api/v1/community/submissions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
        .then(function (r) {
          return r.json().then(function (d) {
            return { ok: r.ok, data: d };
          });
        })
        .then(function (res) {
          if (!res.ok) {
            if (status) status.textContent = "Validation error: " + (res.data.detail || "check fields");
            return;
          }
          if (status) status.textContent = "Queued submission #" + res.data.id + " (" + res.data.status + ") in SQLite backend.";
          commForm.reset();
        })
        .catch(function () {
          if (status) status.textContent = "Static mode: run 'python3 -m src.research_signals.api_server' to submit live.";
        });
    });
  }
})();
