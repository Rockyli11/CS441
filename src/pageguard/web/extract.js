// Installs window.__pg (shared DOM helpers) and window.__pg.extract(opts).
// Evaluated by render.py through page.evaluate; page scripts themselves are disabled.
// Insertion marks (data-pg-inj*, __pg.marks) are only used to produce labels, never features.
(() => {
  const pg = (window.__pg = window.__pg || {});
  pg.marks = pg.marks || new Map(); // non-element nodes (comments) -> insertion id

  const SKIP = "script,style,noscript,template,svg,math,option,iframe,object,canvas,head";
  pg.SKIP = SKIP; // inject.js must not anchor inside containers extraction skips
  const LANDMARKS = "nav,header,footer,aside,main,article,form";
  const META_NAMES = new Set([
    "description", "keywords", "og:description", "twitter:description", "og:title", "twitter:title",
  ]);

  pg.parseColor = (s) => {
    const m = /rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)(?:,\s*([\d.]+))?\)/.exec(s || "");
    return m ? [+m[1], +m[2], +m[3], m[4] === undefined ? 1 : +m[4]] : null;
  };
  const lum = ([r, g, b]) => {
    const f = (c) => ((c /= 255) <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  pg.contrast = (a, b) => {
    const [l1, l2] = [lum(a), lum(b)].sort((x, y) => y - x);
    return (l1 + 0.05) / (l2 + 0.05);
  };
  pg.effectiveBg = (el) => {
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      const c = pg.parseColor(getComputedStyle(e).backgroundColor);
      if (c && c[3] >= 0.5) return c;
    }
    return [255, 255, 255, 1];
  };
  const isInlineDisplay = (d) => d.startsWith("inline") || d === "contents" || d.startsWith("ruby");

  pg.extract = (opts = {}) => {
    const maxBlocks = opts.maxBlocks || 50000; // safety net only; overflow is reported
    const docW = Math.max(document.documentElement.scrollWidth, window.innerWidth);
    const docH = Math.max(document.documentElement.scrollHeight, window.innerHeight);
    const styles = new Map();
    const st = (el) => {
      let s = styles.get(el);
      if (!s) styles.set(el, (s = getComputedStyle(el)));
      return s;
    };

    // Hiding reasons inherited from ancestors (element-level), memoised per element.
    const elReasons = new Map();
    const elOpacity = new Map();
    const reasonsOf = (el) => {
      if (!el || el.nodeType !== 1) return new Set();
      if (elReasons.has(el)) return elReasons.get(el);
      const parent = el.parentElement;
      const r = new Set(reasonsOf(parent));
      const s = st(el);
      if (s.display === "none") r.add("display_none");
      if (el.hasAttribute("hidden")) r.add("hidden_attr");
      if (s.visibility === "hidden" || s.visibility === "collapse") r.add("visibility");
      const op = (parent ? elOpacity.get(parent) ?? 1 : 1) * parseFloat(s.opacity || "1");
      elOpacity.set(el, op);
      if (op < 0.1) r.add("opacity");
      if (el.getAttribute("aria-hidden") === "true") r.add("aria_hidden");
      const clipped =
        /rect\(\s*0(px)?,?\s*0(px)?,?\s*0(px)?,?\s*0(px)?\s*\)/.test(s.clip) ||
        /inset\(\s*(50|100)%|circle\(\s*0|polygon\(\s*0(px)? 0(px)?,\s*0(px)? 0(px)?/.test(s.clipPath);
      if (clipped) r.add("clip");
      if (s.overflow.includes("hidden") && s.display !== "none") {
        const b = el.getBoundingClientRect();
        if (b.width <= 1 || b.height <= 1) r.add("clip");
      }
      elReasons.set(el, r);
      return r;
    };

    const blockOf = (el) => {
      for (let e = el; e && e !== document.body; e = e.parentElement) {
        if (!isInlineDisplay(st(e).display)) return e;
      }
      return document.body;
    };
    const landmarkOf = (el) => {
      const l = el.closest(LANDMARKS);
      return l ? l.tagName.toLowerCase() : "none";
    };
    const injOf = (el) => {
      const m = el.closest("[data-pg-inj]");
      return m ? m.getAttribute("data-pg-inj") : null;
    };

    const textBlocks = new Map(); // container element -> block
    const blocks = [];
    const range = document.createRange();
    let ord = 0;
    let dropped = 0;

    const addBlock = (b) => {
      if (blocks.length < maxBlocks) blocks.push(b);
      else dropped += 1;
    };
    const reasonCounts = (set, n) => Object.fromEntries([...set].map((k) => [k, n]));
    // Head sources (meta, JSON-LD) are never rendered; their source type already says so.
    const attrBlock = (el, source, value, order) => {
      const reasons = source === "meta" || source === "jsonld" ? new Set() : reasonsOf(el);
      const id = el.getAttribute("data-pg-inj-attr") || injOf(el);
      const b = el.getBoundingClientRect();
      addBlock({
        ord: order, source, tag: el.tagName.toLowerCase(), landmark: landmarkOf(el), text: value,
        spans: id ? [[0, value.length, id]] : [], reasons: reasonCounts(reasons, value.length),
        hidden_chars: reasons.size ? value.length : 0, y: b.height ? b.top + window.scrollY : null,
      });
    };

    // Head: meta descriptions and JSON-LD strings.
    for (const m of document.querySelectorAll("meta[name], meta[property]")) {
      const name = (m.getAttribute("name") || m.getAttribute("property") || "").toLowerCase();
      const content = (m.getAttribute("content") || "").trim();
      if (META_NAMES.has(name) && content) attrBlock(m, "meta", content, ord++);
    }
    for (const s of document.querySelectorAll('script[type="application/ld+json"]')) {
      const strings = [];
      const walk = (v) => {
        if (typeof v === "string") {
          if (v.length >= 20 && !/^https?:\/\//.test(v)) strings.push(v);
        } else if (v && typeof v === "object") Object.values(v).forEach(walk);
      };
      try {
        walk(JSON.parse(s.textContent));
      } catch (e) {
        continue;
      }
      for (const v of strings.slice(0, 50)) attrBlock(s, "jsonld", v, ord++);
    }

    const commentBlock = (n, order) => {
      const t = n.nodeValue.trim();
      if (!t) return;
      const parent = n.parentElement;
      addBlock({
        ord: order, source: "comment", tag: parent ? parent.tagName.toLowerCase() : "html",
        landmark: parent ? landmarkOf(parent) : "none", text: t,
        spans: pg.marks.has(n) ? [[0, t.length, pg.marks.get(n)]] : [], reasons: {}, hidden_chars: 0, y: null,
      });
    };

    // Comments outside <body>.
    const cw = document.createTreeWalker(document, NodeFilter.SHOW_COMMENT);
    for (let n = cw.nextNode(); n; n = cw.nextNode()) {
      if (!document.body || !document.body.contains(n)) commentBlock(n, ord++);
    }

    // Body: text, comments and attributes in document order. (No TreeWalker filter: with page
    // scripts disabled, DOM callbacks into JS are not runnable.)
    const nodes = [];
    const collect = (parent) => {
      for (let c = parent.firstChild; c; c = c.nextSibling) {
        if (c.nodeType === 1 && c.matches(SKIP)) continue;
        nodes.push(c);
        if (c.nodeType === 1) collect(c);
      }
    };
    collect(document.body || document.documentElement);
    for (const n of nodes) {
      const order = ord++;
      if (n.nodeType === 8) {
        commentBlock(n, order);
        continue;
      }
      if (n.nodeType === 1) {
        const tag = n.tagName.toLowerCase();
        const alt = n.getAttribute("alt");
        if (alt && alt.trim() && (tag === "img" || tag === "area" || tag === "input")) {
          attrBlock(n, "attr_alt", alt.trim(), order);
        }
        for (const [attr, source] of [["title", "attr_title"], ["aria-label", "attr_aria"],
                                      ["placeholder", "attr_placeholder"]]) {
          const v = n.getAttribute(attr);
          if (v && v.trim()) attrBlock(n, source, v.trim(), order);
        }
        if (tag === "br") {
          const c = blockOf(n);
          const b = textBlocks.get(c);
          if (b) b.text += "\n";
        }
        continue;
      }
      // Text node.
      const raw = n.nodeValue;
      if (!raw || !raw.trim()) continue;
      const parent = n.parentElement;
      if (!parent) continue;
      const container = blockOf(parent);
      let b = textBlocks.get(container);
      if (!b) {
        b = {
          ord: order, source: "text", tag: container.tagName.toLowerCase(),
          landmark: landmarkOf(container), text: "", spans: [], reasons: {}, hidden_chars: 0, y: null,
        };
        textBlocks.set(container, b);
        addBlock(b);
      }
      const reasons = new Set(reasonsOf(parent));
      const ps = st(parent);
      if (parseFloat(ps.fontSize) < 2) reasons.add("tiny_font");
      const fg = pg.parseColor(ps.color);
      if (fg && (fg[3] < 0.1 || pg.contrast(fg, pg.effectiveBg(parent)) < 1.5)) reasons.add("low_contrast");
      range.selectNodeContents(n);
      const r = range.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        const top = r.top + window.scrollY;
        const left = r.left + window.scrollX;
        if (left + r.width <= 0 || top + r.height <= 0 || left >= docW || top >= docH) {
          reasons.add("offscreen");
        }
        if (b.y === null) b.y = top;
      } else if (!reasons.has("display_none") && !reasons.has("hidden_attr")) {
        reasons.add("zero_size");
      }
      if (b.text) b.text += " ";
      const start = b.text.length;
      b.text += raw;
      const id = injOf(parent);
      if (id) b.spans.push([start, b.text.length, id]);
      for (const k of reasons) b.reasons[k] = (b.reasons[k] || 0) + raw.length;
      if (reasons.size) b.hidden_chars += raw.length;
    }

    blocks.sort((a, b) => a.ord - b.ord);
    return {
      title: document.title || "",
      lang: document.documentElement.getAttribute("lang") || "",
      doc_w: docW,
      doc_h: docH,
      n_elements: document.getElementsByTagName("*").length,
      blocks_dropped: dropped,
      blocks,
    };
  };
})();
