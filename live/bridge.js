/* Runs the real DeepShield page inside a Streamlit component.
 * The page calls /api/analyze, /api/metrics and /api/report/<id>; here those calls travel
 * to the Python side of the component instead, which runs the same pipeline (app/services).
 */
(() => {
  "use strict";
  const pending = new Map();
  let metrics = null;
  const metricsWaiters = [];

  const send = (type, extra) => window.parent.postMessage({ isStreamlitMessage: true, type, ...extra }, "*");
  const setValue = (value) => send("streamlit:setComponentValue", { value, dataType: "json" });

  window.addEventListener("message", (event) => {
    const data = event.data || {};
    if (data.type !== "streamlit:render") return;
    const args = data.args || {};
    if (args.metrics && !metrics) {
      metrics = args.metrics;
      metricsWaiters.splice(0).forEach((resolve) => resolve(metrics));
    }
    const responses = args.responses || {};
    for (const [nonce, body] of Object.entries(responses)) {
      const waiter = pending.get(nonce);
      if (waiter) { pending.delete(nonce); waiter(body); }
    }
  });

  const ask = (request) => new Promise((resolve) => {
    const nonce = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    pending.set(nonce, resolve);
    setValue({ nonce, ...request });
  });

  const toBase64 = (blob) => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });

  const json = (status, body) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const realFetch = window.fetch.bind(window);

  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    if (url.startsWith("/api/analyze")) {
      const file = init.body.get("file");
      const reply = await ask({ kind: "analyze", name: file.name, type: file.type, b64: await toBase64(file) });
      return json(reply.status || 200, reply.body);
    }
    if (url.startsWith("/api/metrics")) {
      const m = metrics || await new Promise((resolve) => metricsWaiters.push(resolve));
      return json(m ? 200 : 404, m || {});
    }
    return realFetch(input, init);
  };

  // PDF reports: the link points at /api/report/<id>; build it on the Python side instead.
  document.addEventListener("click", async (event) => {
    const link = event.target.closest && event.target.closest("a[href^='/api/report/']");
    if (!link) return;
    event.preventDefault();
    const reply = await ask({ kind: "report", id: link.getAttribute("href").split("/").pop() });
    if (!reply.body || !reply.body.pdf) return;
    const bytes = Uint8Array.from(atob(reply.body.pdf), (c) => c.charCodeAt(0));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
    a.download = "deepshield-report.pdf";
    document.body.appendChild(a); a.click(); a.remove();
  }, true);

  // Keep the frame as tall as the page.
  let last = 0;
  const resize = () => {
    const h = Math.ceil(document.documentElement.scrollHeight);
    if (Math.abs(h - last) > 2) { last = h; send("streamlit:setFrameHeight", { height: h }); }
  };
  new ResizeObserver(resize).observe(document.documentElement);
  window.addEventListener("load", resize);
  send("streamlit:componentReady", { apiVersion: 1 });
})();
