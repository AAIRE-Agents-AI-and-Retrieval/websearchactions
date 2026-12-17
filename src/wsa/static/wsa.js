/* WebSearchActions public pages: the only script (no framework, no build step).
   - theme (?theme=light|dark) and the human/agent view switch (the server renders both views;
     ?view=agent selects the agent view on the server, the switch changes it without a reload)
   - copy buttons ([data-copy] = id of the element whose text is copied)
   - live search on "/": before the first search only the step overview shows (data-state="idle"
     on #app); the first search switches to the two result steps. It reads the NDJSON stream /api/v1/stream with fetch() and shows one card
     per site. Results of different sites are never merged. Text from third-party sites is only
     inserted as escaped text, and only http(s) links are made clickable. */
(function () {
  "use strict";
  var root = document.documentElement;
  var params = new URLSearchParams(location.search);
  var theme = params.get("theme");
  if (theme === "light" || theme === "dark") root.setAttribute("data-theme", theme);

  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function safeHref(u) {
    try {
      var url = new URL(u, location.href);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : "";
    } catch (e) { return ""; }
  }
  function host(u) { try { return new URL(u).host.replace(/^www\./, ""); } catch (e) { return String(u || ""); } }
  function secs(ms) { return (Number(ms || 0) / 1000).toFixed(1) + " s"; }

  // ------------------------------------------------------------------ view switch
  function hrefFor(view) {
    var p = new URLSearchParams(location.search);
    if (view === "agent") p.set("view", "agent"); else p.delete("view");
    var s = p.toString();
    return location.pathname + (s ? "?" + s : "") + location.hash;
  }

  function updateSwitchLinks() {
    var view = root.getAttribute("data-view");
    document.querySelectorAll(".vs nav a").forEach(function (a) {
      a.setAttribute("href", hrefFor(a.dataset.view));
      if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
  }

  function setView(view) {
    root.setAttribute("data-view", view);
    history.replaceState(null, "", hrefFor(view));
    updateSwitchLinks();
  }

  function initSwitch() {
    var wrap = $("vs");
    if (!wrap) return;
    var timer = null;
    var still = params.get("still") === "1";
    function show() { clearTimeout(timer); wrap.classList.remove("hide"); }
    function later(ms) {
      clearTimeout(timer);
      if (still) return;
      timer = setTimeout(function () { wrap.classList.add("hide"); }, ms);
    }
    wrap.querySelectorAll("nav a").forEach(function (a) {
      a.addEventListener("click", function (e) {
        e.preventDefault();
        setView(a.dataset.view);
        later(3000);
      });
    });
    // Auto-hide: 2500 ms after load, 700 ms after the pointer leaves, 1500 ms after focus leaves.
    wrap.addEventListener("mouseenter", show);
    wrap.addEventListener("mouseleave", function () { later(700); });
    wrap.addEventListener("focusin", show);
    wrap.addEventListener("focusout", function () { later(1500); });
    wrap.querySelector(".handle").addEventListener("click", function () { show(); later(3000); });
    updateSwitchLinks();
    later(2500);
  }

  // ------------------------------------------------------------------ copy buttons
  function initCopy() {
    document.querySelectorAll("[data-copy]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var target = $(btn.dataset.copy);
        var text = target ? target.textContent : "";
        var status = btn.dataset.status ? $(btn.dataset.status) : null;
        var label = btn.textContent;
        function done(msg) {
          if (status) { status.textContent = msg; setTimeout(function () { status.textContent = ""; }, 1800); }
          else { btn.textContent = msg; setTimeout(function () { btn.textContent = label; }, 1500); }
        }
        if (navigator.clipboard && window.isSecureContext) {
          navigator.clipboard.writeText(text).then(function () { done("Copied"); }, function () { done("Copy failed"); });
        } else done("Copy failed");
      });
    });
  }

  // ------------------------------------------------------------------ live search
  function initSearch() {
    var app = $("app"), form = $("qform");
    if (!app || !form) return;
    var SITES = app.dataset.sites || "";
    var DEADLINE = app.dataset.deadline || "20";
    var controller = null, clockTimer = null, started = 0;
    var sites = {};
    var stream = $("agent-stream");

    var WHY = {
      timeout: "The site did not answer within the " + DEADLINE + " s deadline. Try it later, or open its search directly.",
      robots_disallowed: "The site's robots.txt does not allow our bot to use its search.",
      robots_unavailable: "We could not read the site's robots.txt, so we did not search it.",
      site_opted_out: "The site asked not to be searched by this service.",
      blocked_address: "The site's address is not public, so we did not fetch it.",
      rate_limited: "Your search budget ran out before this site was searched. Try again later.",
      host_busy: "Another search to this site is running. Try again in a few seconds.",
      network_error: "We could not connect to the site.",
      too_many_redirects: "The site redirected too often.",
      unknown_site: "This site is not in the registry."
    };

    function msg(text, isError) {
      var box = $("msg");
      if (!text) { box.hidden = true; box.textContent = ""; return; }
      box.textContent = text;
      box.className = "msg-box" + (isError ? " err" : "");
      box.hidden = false;
    }

    function tpl(t) {
      t = String(t || "");
      var i = t.indexOf("{");
      return i < 0 ? esc(t) : esc(t.slice(0, i)) + "<i>" + esc(t.slice(i)) + "</i>";
    }
    function shortGenre(g) { return String(g || "").split(",")[0].split("&")[0].trim(); }
    function linkTo(u, text) {
      var href = safeHref(u);
      if (!href) return "<span>" + esc(text) + "</span>";
      return '<a href="' + esc(href) + '" rel="noopener nofollow noreferrer">' + esc(text) + "</a>";
    }

    function badge(st) {
      if (st.state === "queued") return '<span class="st st-wait">queued</span>';
      if (st.state === "run") return '<span class="st st-run"><span class="spin" aria-hidden="true"></span>searching</span>';
      var ev = st.ev, n = (ev.links || []).length;
      if (ev.event === "site_done" && n) return '<span class="st st-ok">' + n + " result link" + (n === 1 ? "" : "s") + "</span>";
      if (ev.event === "site_done") return '<span class="st st-empty">0 result links</span>';
      return '<span class="st st-fail">' + esc(ev.status || "failed") + "</span>";
    }

    function laneHTML(rank) {
      var st = sites[rank], r = st.site, ev = st.ev, body, foot;
      if (st.state === "queued" || st.state === "run") {
        body = '<div class="sk sk70"></div><div class="sk sk45"></div><div class="sk sk58"></div>';
        foot = "<span>" + (st.state === "run" ? "waiting for the site" : "queued") + "</span><span>1 request/s per host · " + esc(DEADLINE) + " s deadline</span>";
      } else {
        var links = ev.links || [];
        var page = ev.final_url || ev.url;
        var timing = (ev.http_status ? "HTTP " + esc(ev.http_status) : "no HTTP answer") + " · " + secs(ev.elapsed_ms);
        if (ev.event === "site_done" && links.length) {
          body = "<ul>" + links.map(function (l) {
            var href = safeHref(l.url);
            var label = esc(l.text || l.url);
            var a = href ? '<a href="' + esc(href) + '" rel="noopener nofollow noreferrer" title="' + esc(l.url) + '">' + label + "</a>" : "<span>" + label + "</span>";
            return "<li>" + a + '<span class="u">' + esc(String(l.url || "").replace(/^https?:\/\//, "")) + "</span></li>";
          }).join("") + "</ul>";
          foot = "<span>" + timing + "</span>" + linkTo(page, "Open the site’s result page");
        } else if (ev.event === "site_done") {
          body = '<p class="msg">The site answered, but we found no result links on its page. It may have no match, or it may show results in a way we cannot read.</p>';
          foot = "<span>" + timing + "</span>" + linkTo(page, "Check the page yourself");
        } else {
          var why = WHY[ev.status] || (ev.status === "http_error" && ev.http_status
            ? "The site answered with HTTP " + ev.http_status + "."
            : "The search could not run (" + (ev.status || ev.error || "error") + ").");
          body = '<p class="msg">' + esc(why) + "</p>";
          foot = "<span>" + timing + "</span>" + (ev.url ? linkTo(ev.url, "Open the site’s search") : "");
        }
      }
      return '<div class="lane-h"><b><span>' + rank + "</span>" + esc(host(r.url)) + "</b>" + badge(st) + "</div>" +
        '<div class="sent" title="' + esc(st.url || "") + '">' + esc(st.url || "") + "</div>" +
        '<div class="lane-b">' + body + '</div><div class="lane-f">' + foot + "</div>";
    }

    function renderLane(rank) {
      var el = document.querySelector('.lane[data-rank="' + rank + '"]');
      if (!el) return;
      el.innerHTML = laneHTML(rank);
      el.classList.remove("nudge"); void el.offsetWidth; el.classList.add("nudge");
    }

    function renderTally(doneEv) {
      var c = { ok: 0, empty: 0, run: 0, wait: 0, fail: 0 };
      Object.keys(sites).forEach(function (k) {
        var s = sites[k];
        if (s.state === "queued") c.wait++; else if (s.state === "run") c.run++;
        else if (s.ev.event === "site_failed") c.fail++; else if ((s.ev.links || []).length) c.ok++; else c.empty++;
      });
      var parts = [];
      if (c.ok) parts.push('<span class="st st-ok">' + c.ok + " with links</span>");
      if (c.empty) parts.push('<span class="st st-empty">' + c.empty + " answered, no links</span>");
      if (c.run) parts.push('<span class="st st-run">' + c.run + " searching</span>");
      if (c.wait) parts.push('<span class="st st-wait">' + c.wait + " queued</span>");
      if (c.fail) parts.push('<span class="st st-fail">' + c.fail + " failed</span>");
      if (doneEv) parts.push('<span class="pill">done · ' + doneEv.sites + " sites · " + secs(doneEv.elapsed_ms) + "</span>");
      $("tally").innerHTML = parts.join("");
    }

    function streamLine(text, cls) {
      if (!stream) return;
      var line = document.createElement("span");
      line.className = "ev" + (cls ? " " + cls : "");
      line.textContent = text;
      stream.appendChild(line);
    }

    function apply(ev) {
      if (ev.event === "selected") {
        var results = ev.results || [];
        $("s1sub").textContent = (ev.selector || "") + " selector · top " + ev.k + (SITES ? " of " + SITES + " sites" : "") + " · " + secs(ev.elapsed_ms);
        if (ev.budget) {
          msg("Your search budget has " + ev.budget.remaining + " search" + (ev.budget.remaining === 1 ? "" : "es") +
            " left in this window, so only " + ev.budget.remaining + " of the " + ev.budget.requested_k + " sites you asked for are searched.");
        }
        if (!results.length) {
          $("sel").innerHTML = '<div class="row"><p class="empty">No site matched. Try other words, or remove the language or genre filter.</p></div>';
          $("lanes").innerHTML = "";
          return;
        }
        $("sel").innerHTML = results.map(function (r, i) {
          var rank = i + 1;
          var score = typeof r.score === "number" ? r.score.toFixed(3) : "";
          return '<div class="row nudge"><span class="rk">' + rank + '</span><div class="min-w-0"><div class="t" title="' + esc(r.title) + '">' + esc(r.title || host(r.url)) +
            '</div><div class="d">' + esc(r.url) + '</div></div><span class="sc tip" data-tip="reranker score">' + score + "</span>" +
            '<p class="desc">' + esc(r.description) + "</p>" +
            '<div class="meta">' + (r.genre ? '<span class="pill">' + esc(shortGenre(r.genre)) + "</span>" : "") +
            (r.language ? '<span class="pill">' + esc(r.language) + "</span>" : "") +
            '<span class="tpl" title="search URL template">' + tpl(r.url_template) + "</span></div></div>";
        }).join("");
        $("lanes").innerHTML = results.map(function (r, i) {
          sites[i + 1] = { site: r, state: "queued", url: null, ev: null };
          return '<article class="lane" data-rank="' + (i + 1) + '" aria-label="' + esc(host(r.url)) + '"></article>';
        }).join("");
        results.forEach(function (r, i) { renderLane(i + 1); });
        renderTally();
      } else if (ev.event === "site_started" && sites[ev.rank]) {
        sites[ev.rank].state = "run"; sites[ev.rank].url = ev.url; renderLane(ev.rank); renderTally();
      } else if ((ev.event === "site_done" || ev.event === "site_failed") && sites[ev.rank]) {
        sites[ev.rank].state = "done"; sites[ev.rank].ev = ev; renderLane(ev.rank); renderTally();
      } else if (ev.event === "done") {
        renderTally(ev);
      }
    }

    function stopClock() { clearInterval(clockTimer); clockTimer = null; $("stop").hidden = true; }

    function reset() {
      if (controller) controller.abort();
      stopClock();
      sites = {};
      msg("");
      if (stream) stream.textContent = "";
      $("lanes").innerHTML = ""; $("tally").innerHTML = "";
      $("sel").innerHTML = '<div class="row"><span class="rk">1</span><div class="sk sk60 mt-1"></div><span></span><div class="desc"><div class="sk sk90"></div></div></div>' +
        '<div class="row"><span class="rk">2</span><div class="sk sk48 mt-1"></div><span></span><div class="desc"><div class="sk sk80"></div></div></div>' +
        '<div class="row"><span class="rk">3</span><div class="sk sk54 mt-1"></div><span></span><div class="desc"><div class="sk sk85"></div></div></div>';
    }

    function errorText(status, body, retry) {
      var text = (body && body.error) || "";
      if (status === 429) {
        var wait = retry ? " Try again in about " + (retry >= 3600 ? Math.round(retry / 3600) + " hour" + (retry >= 7200 ? "s" : "") : Math.max(1, Math.round(retry / 60)) + " minute" + (retry >= 120 ? "s" : "")) + "." : "";
        text = text || "too many requests";
        return text.charAt(0).toUpperCase() + text.slice(1) + "." + wait;
      }
      if (status === 503) return "The site registry is still loading. Try again in a few seconds.";
      return text ? "The search could not start: " + text + "." : "The search could not start (HTTP " + status + ").";
    }

    function readLines(resp, signal) {
      var reader = resp.body.getReader(), decoder = new TextDecoder(), buf = "";
      function handle(line) {
        if (!line.trim()) return;
        streamLine(line);
        var ev;
        try { ev = JSON.parse(line); } catch (e) { return; }
        apply(ev);
      }
      function pump() {
        return reader.read().then(function (r) {
          if (r.done) { handle(buf); return; }
          buf += decoder.decode(r.value, { stream: true });
          var parts = buf.split("\n");
          buf = parts.pop();
          parts.forEach(handle);
          if (!signal.aborted) return pump();
        });
      }
      return pump();
    }

    function run() {
      var q = $("q").value.trim();
      if (!q) { $("q").focus(); return; }
      // First search: the step overview gives way to the two result steps.
      app.setAttribute("data-state", "run");
      reset();
      var p = new URLSearchParams();
      p.set("q", q);
      ["k", "language", "genre"].forEach(function (name) { var v = $(name).value; if (v) p.set(name, v); });
      var page = new URLSearchParams(p);
      if (root.getAttribute("data-view") === "agent") page.set("view", "agent");
      history.replaceState(null, "", "/?" + page.toString());
      updateSwitchLinks();
      $("s1sub").textContent = "ranking sites…";
      streamLine("# GET /api/v1/stream?" + p.toString(), "wait");
      controller = new AbortController();
      var signal = controller.signal;
      started = Date.now();
      $("stop").hidden = false;
      clockTimer = setInterval(function () { $("clock").textContent = secs(Date.now() - started); }, 100);
      fetch("/api/v1/stream?" + p.toString(), { signal: signal, headers: { Accept: "application/x-ndjson" }, credentials: "omit" })
        .then(function (resp) {
          if (!resp.ok) {
            var retry = parseInt(resp.headers.get("retry-after") || "0", 10);
            return resp.json().catch(function () { return null; }).then(function (body) {
              streamLine(JSON.stringify({ http_status: resp.status, body: body }));
              $("s1sub").textContent = "not started";
              $("sel").innerHTML = "";
              msg(errorText(resp.status, body, retry), true);
            });
          }
          return readLines(resp, signal);
        })
        .catch(function (e) {
          if (e && e.name === "AbortError") { msg("Stopped. Searches already sent to sites may still finish on the server."); return; }
          msg("The connection to the server broke off. Results above are what arrived.", true);
        })
        .then(function () { stopClock(); $("clock").textContent = secs(Date.now() - started); });
    }

    form.addEventListener("submit", function (e) { e.preventDefault(); run(); });
    $("stop").addEventListener("click", function () { if (controller) controller.abort(); });

    // A shared link /?q=... runs the search once on load.
    var q0 = params.get("q");
    ["k", "language", "genre"].forEach(function (name) {
      var v = params.get(name), sel = $(name);
      if (v && sel && Array.prototype.some.call(sel.options, function (o) { return o.value === v; })) sel.value = v;
    });
    if (q0) { $("q").value = q0; run(); }
  }

  function init() { initSwitch(); initCopy(); initSearch(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
