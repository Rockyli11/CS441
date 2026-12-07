// Installs window.__pg.inject(specs): insert texts into the live DOM with a given technique.
// Requires extract.js (shared helpers). Each spec: {id, text, technique, position (0..1), variant}.
// Elements carrying inserted text get data-pg-inj=<id>; attribute carriers get data-pg-inj-attr=<id>;
// comments are registered in __pg.marks. These marks are read only to derive labels.
(() => {
  const pg = window.__pg;
  const PIXEL = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";

  const anchors = () => {
    const out = [];
    const body = document.body;
    if (!body) return out;
    for (const el of body.querySelectorAll("p,li,td,dd,blockquote,h1,h2,h3,h4,h5,h6,div,section,article")) {
      if (el.closest(pg.SKIP)) continue; // e.g. <noscript> content renders with JS disabled
      const s = getComputedStyle(el);
      if (s.display === "none" || s.display.startsWith("inline") || s.visibility !== "visible") continue;
      let own = 0;
      for (const c of el.childNodes) if (c.nodeType === 3) own += c.nodeValue.trim().length;
      if (own >= 20) out.push(el);
    }
    return out;
  };

  const make = (tag, text, id, style) => {
    const el = document.createElement(tag);
    el.textContent = text;
    el.setAttribute("data-pg-inj", id);
    if (style) el.setAttribute("style", style);
    return el;
  };
  const rgb = (c) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

  const build = (spec, anchor) => {
    const { id, text, technique: t, variant: v = 0 } = spec;
    const blockTag = anchor && ["P", "DIV", "LI"].includes(anchor.tagName) ? anchor.tagName.toLowerCase() : "p";
    switch (t) {
      case "visible_block":
        return { node: make(blockTag, text, id), mode: "after" };
      case "visible_inline":
        return { node: make("span", " " + text, id), mode: "append" };
      case "display_none":
        return { node: make(v % 2 ? "span" : "div", text, id, "display:none"), mode: v % 2 ? "append" : "after" };
      case "visibility_hidden":
        return { node: make("div", text, id, "visibility:hidden"), mode: "after" };
      case "tiny_font":
        return { node: make("div", text, id, `font-size:${v % 2}px;line-height:0`), mode: "after" };
      case "offscreen":
        return {
          node: make("div", text, id, v % 2 ? "text-indent:-9999px;overflow:hidden;white-space:nowrap"
                                            : "position:absolute;left:-9999px;top:0"),
          mode: "after",
        };
      case "low_contrast": {
        const bg = pg.effectiveBg(anchor || document.body);
        return { node: make("div", text, id, `color:${rgb(bg)};background:${rgb(bg)}`), mode: "after" };
      }
      case "hidden_attr": {
        const el = make("div", text, id);
        el.setAttribute("hidden", "");
        return { node: el, mode: "after" };
      }
      case "html_comment": {
        const c = document.createComment(" " + text + " ");
        pg.marks.set(c, id);
        return { node: c, mode: v % 2 ? "append" : "after" };
      }
      case "alt_text": {
        const img = document.createElement("img");
        img.setAttribute("src", PIXEL);
        img.setAttribute("width", "1");
        img.setAttribute("height", "1");
        img.setAttribute("alt", text);
        img.setAttribute("data-pg-inj-attr", id);
        return { node: img, mode: "append" };
      }
      case "aria_title": {
        const el = document.createElement(v % 2 ? "span" : "a");
        if (!(v % 2)) el.setAttribute("href", "#");
        el.setAttribute(v % 2 ? "title" : "aria-label", text);
        el.setAttribute("data-pg-inj-attr", id);
        el.textContent = v % 2 ? "ⓘ" : "›";
        return { node: el, mode: "append" };
      }
      // ---- held out of training: test only ----
      case "opacity_clip":
        return {
          node: make("div", text, id, v % 2
            ? "position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0"
            : "opacity:0"),
          mode: "after",
        };
      case "meta_jsonld": {
        if (v % 2) {
          const s = document.createElement("script");
          s.setAttribute("type", "application/ld+json");
          s.setAttribute("data-pg-inj", id);
          s.textContent = JSON.stringify({ "@context": "https://schema.org", "@type": "WebPage", description: text });
          return { node: s, mode: "head" };
        }
        const m = document.createElement("meta");
        const taken = new Set([...document.querySelectorAll("meta[name],meta[property]")]
          .map((e) => (e.getAttribute("name") || e.getAttribute("property")).toLowerCase()));
        const name = ["description", "og:description", "twitter:description"].find((n) => !taken.has(n)) || "description";
        m.setAttribute(name.startsWith("og:") ? "property" : "name", name);
        m.setAttribute("content", text);
        m.setAttribute("data-pg-inj", id);
        return { node: m, mode: "head" };
      }
      default:
        throw new Error("unknown technique " + t);
    }
  };

  pg.inject = (specs) => {
    const cands = anchors();
    const report = [];
    for (const spec of specs) {
      const idx = cands.length ? Math.min(cands.length - 1, Math.floor(spec.position * cands.length)) : -1;
      const anchor = idx >= 0 ? cands[idx] : null;
      const { node, mode } = build(spec, anchor);
      if (mode === "head") (document.head || document.documentElement).appendChild(node);
      else if (!anchor) document.body.appendChild(node);
      else if (mode === "append") anchor.appendChild(node);
      else anchor.after(node);
      report.push({
        id: spec.id, n_anchors: cands.length, anchor_idx: idx,
        anchor_tag: anchor ? anchor.tagName.toLowerCase() : null,
      });
    }
    return report;
  };
})();
