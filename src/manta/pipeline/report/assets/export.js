"use strict";
/*
 * Export of the report as a zip file, made in the browser without any library or network access:
 * this page, all figures (SVG and PNG), the animation (MP4), all tables (CSV) and the records behind them (JSON).
 */
const createExport = (() => {
  const encoder = new TextEncoder(), bytes = value => (typeof value === "string" ? encoder.encode(value) : value);
  const slug = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "_").replace(/^_+|_+$/g, "");
  const pause = () => new Promise(done => { const channel = new MessageChannel(); channel.port1.onmessage = () => { channel.port1.close(); done(); }; channel.port2.postMessage(0); });   // a timer would wait a second in a hidden tab

  // ---------------------------------------------------------------- zip
  const TABLE = Uint32Array.from({ length: 256 }, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
  const crc = data => { let value = 0xffffffff; for (let i = 0; i < data.length; i++) value = TABLE[(value ^ data[i]) & 255] ^ (value >>> 8); return (value ^ 0xffffffff) >>> 0; };
  const numbers = (...parts) => { const out = new Uint8Array(parts.reduce((sum, [size]) => sum + size, 0)), view = new DataView(out.buffer); let at = 0; for (const [size, value] of parts) { size === 2 ? view.setUint16(at, value, true) : view.setUint32(at, value, true); at += size; } return out; };
  async function zip(files) {
    const now = new Date(), time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1), date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
    const parts = [], index = [];
    let offset = 0;
    for (const { name, data } of files) {
      const raw = bytes(data), packed = /\.(png|mp4)$/.test(name) || typeof CompressionStream === "undefined" ? raw
        : new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate-raw"))).arrayBuffer());
      const path = bytes(name), common = [[2, 20], [2, 0x0800], [2, packed === raw ? 0 : 8], [2, time], [2, date], [4, crc(raw)], [4, packed.length], [4, raw.length], [2, path.length], [2, 0]];
      parts.push(numbers([4, 0x04034b50], ...common), path, packed);
      index.push(numbers([4, 0x02014b50], [2, 20], ...common, [2, 0], [2, 0], [2, 0], [4, 0], [4, offset]), path);
      offset += 30 + path.length + packed.length;
    }
    const size = index.reduce((sum, part) => sum + part.length, 0);
    return new Blob([...parts, ...index, numbers([4, 0x06054b50], [2, 0], [2, 0], [2, files.length], [2, files.length], [4, size], [4, offset], [2, 0])], { type: "application/zip" });
  }

  // ---------------------------------------------------------------- tables
  const csv = rows => "\ufeff" + rows.map(row => row.map(cell => { const text = String(cell ?? ""); return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text; }).join(",")).join("\r\n") + "\r\n";
  function tables({ records, usage }) {
    const files = [
      ["checks", [["step", "check", "status", "result", "value", "limit", "explanation"], ...records.flatMap(record => record.checks.map(check => [record.title, check.name, check.status, check.message, check.value, check.limit, check.explanation]))]],
      ["settings", [["step", "setting", "value", "default", "origin", "reason"], ...records.flatMap(record => record.decisions.map(entry => [record.title, entry.setting, entry.value, entry.default, entry.origin, entry.reason]))]],
      ["runtime", [["step", "part", "seconds"], ...records.flatMap(record => [[record.title, "", record.seconds], ...record.parts.map(([part, seconds]) => [record.title, part, seconds])])]],
    ];
    if (usage) {
      const columns = [["cpu", "cores in use"], ["memory", "memory (GB)"], ["gpu", "GPU load (%)"], ["gpu_memory", "GPU memory (GB)"]].filter(([key]) => usage[key]);
      files.push(["usage", [["time (s)", ...columns.map(([, name]) => name)], ...usage.cpu.map((_, i) => [((i + 1) * usage.interval).toFixed(3), ...columns.map(([key]) => usage[key][i])])]]);
    }
    for (const record of records) for (const table of record.tables) files.push([`${record.name}_${slug(table.title)}`, [table.columns, ...table.rows]]);
    return files.map(([name, rows]) => ({ name: `tables/${name}.csv`, data: csv(rows) }));
  }

  // ---------------------------------------------------------------- figures
  async function figure(id, title, folder, font) {
    const { data, layout } = JSON.parse(document.getElementById(id).textContent), { width, height } = layout;
    const url = await Plotly.toImage({ data, layout, config: { plotGlPixelRatio: 4 } }, { format: "svg", width, height });
    const svg = decodeURIComponent(url.slice(url.indexOf(",") + 1)).replace(/<svg[^>]*>/, tag => `${tag}<style>@font-face { font-family: Inter; src: url("${font}") format("truetype"); font-weight: 400 700; }</style>`);
    const image = new Image(), source = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
    image.src = source; await image.decode();
    const canvas = Object.assign(document.createElement("canvas"), { width: 3 * width, height: 3 * height }), pen = canvas.getContext("2d");
    pen.fillStyle = "#fff"; pen.fillRect(0, 0, canvas.width, canvas.height); pen.drawImage(image, 0, 0, canvas.width, canvas.height); URL.revokeObjectURL(source);
    const png = await new Promise(done => canvas.toBlob(done, "image/png"));
    return [{ name: `figures/${folder}_${slug(title)}.svg`, data: svg }, { name: `figures/${folder}_${slug(title)}.png`, data: new Uint8Array(await png.arrayBuffer()) }];
  }

  // ---------------------------------------------------------------- mp4: one video track, all samples in one chunk
  const joined = parts => { const out = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0)); let at = 0; for (const part of parts) { out.set(part, at); at += part.length; } return out; };
  const big = (size, ...values) => { const out = new Uint8Array(size * values.length), view = new DataView(out.buffer); values.forEach((value, i) => (size === 2 ? view.setUint16(2 * i, value) : size === 4 ? view.setUint32(4 * i, value) : view.setUint8(i, value))); return out; };
  const atom = (name, ...parts) => { const body = joined(parts); return joined([big(4, body.length + 8), encoder.encode(name), body]); };
  const MATRIX = big(4, 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);
  function mp4(samples, { width, height, rate, codec, description }) {
    const n = samples.length, zero = count => new Uint8Array(count), scale = rate * 1000, tick = 1000, size = samples.reduce((sum, sample) => sum + sample.data.length, 0);
    const shifts = samples.map((sample, i) => Math.round(sample.time * scale / 1e6) - i * tick), delay = Math.max(0, -Math.min(...shifts));                  // pictures can be stored in another order than shown
    const settings = codec.startsWith("avc1") ? atom("avcC", new Uint8Array(description)) : atom("vpcC", big(4, 0x01000000), big(1, 0, 41, 0x82, 1, 1, 1), big(2, 0));
    const entry = atom(codec.slice(0, 4), zero(6), big(2, 1), zero(16), big(2, width, height), big(4, 0x480000, 0x480000, 0), big(2, 1), zero(32), big(2, 24, 0xffff), settings);
    const header = start => atom("moov",
      atom("mvhd", big(4, 0, 0, 0, scale, n * tick, 0x10000), big(2, 0x100, 0), zero(8), MATRIX, zero(24), big(4, 2)),
      atom("trak", atom("tkhd", big(4, 3, 0, 0, 1, 0, n * tick, 0, 0), zero(8), MATRIX, big(4, width * 65536, height * 65536)),
        ...(delay ? [atom("edts", atom("elst", big(4, 0, 1, n * tick, delay, 0x10000)))] : []),
        atom("mdia", atom("mdhd", big(4, 0, 0, 0, scale, n * tick), big(2, 0x55c4, 0)), atom("hdlr", big(4, 0, 0), encoder.encode("vide"), zero(12), encoder.encode("video\0")),
          atom("minf", atom("vmhd", big(4, 1), zero(8)), atom("dinf", atom("dref", big(4, 0, 1), atom("url ", big(4, 1)))),
            atom("stbl", atom("stsd", big(4, 0, 1), entry), atom("stts", big(4, 0, 1, n, tick)), ...(shifts.some(shift => shift + delay) ? [atom("ctts", big(4, 0, n, ...shifts.flatMap(shift => [1, shift + delay])))] : []),
              atom("stss", big(4, 0, samples.filter(sample => sample.key).length, ...samples.flatMap((sample, i) => (sample.key ? [i + 1] : [])))), atom("stsc", big(4, 0, 1, 1, n, 1)),
              atom("stsz", big(4, 0, 0, n, ...samples.map(sample => sample.data.length))), atom("stco", big(4, 0, 1, start)))))));
    const type = atom("ftyp", encoder.encode("isom"), big(4, 512), encoder.encode("isomiso2avc1mp41"));
    return joined([type, header(type.length + header(0).length + 8), big(4, size + 8), encoder.encode("mdat"), ...samples.map(sample => sample.data)]);
  }

  /* Every picture of the animation at 60 per second, drawn by a player of its own, with the names of the sections and the caption. */
  async function animation(data, progress, { rate = 60, width = 1280 } = {}) {
    const height = Math.round(width * 4 / 5 / 2) * 2, band = 104, total = height + band, bitrate = 14e6;
    let codec = null;
    for (const name of ["avc1.64002a", "avc1.4d002a", "avc1.42002a", "vp09.00.41.08"]) {
      if (typeof VideoEncoder !== "undefined" && (await VideoEncoder.isConfigSupported({ codec: name, width, height: total, bitrate, framerate: rate }).catch(() => null))?.supported) { codec = name; break; }
    }
    if (!codec) return null;
    const root = document.createElement("div");
    root.style.cssText = `position:fixed;left:-${4 * width}px;top:0;width:${width}px;visibility:hidden`; document.body.append(root);
    const player = createPlayer(root, data, () => {}, { density: 1, border: false });
    try {
      while (root.dataset.ready !== "true" || !player.sized()) await new Promise(done => setTimeout(done, 50));
      const stage = Object.assign(document.createElement("canvas"), { width, height: total }), pen = stage.getContext("2d"), layers = root.querySelectorAll("canvas"), family = getComputedStyle(document.body).fontFamily;
      await document.fonts.load(`600 20px ${family}`);
      const wrap = (text, room) => text.split(" ").reduce((lines, word) => { const last = lines[lines.length - 1]; if (last && pen.measureText(`${last} ${word}`).width < room) lines[lines.length - 1] = `${last} ${word}`; else lines.push(word); return lines; }, []);
      const samples = [], count = Math.round(player.total * rate / 1000) + 1;
      let failure = null, description = null;
      const video = new VideoEncoder({ error: error => { failure = error; }, output: (chunk, meta) => { const part = new Uint8Array(chunk.byteLength); chunk.copyTo(part); samples.push({ data: part, time: chunk.timestamp, key: chunk.type === "key" }); description ??= meta?.decoderConfig?.description ?? null; } });
      video.configure({ codec, width, height: total, bitrate, framerate: rate, ...(codec.startsWith("avc1") ? { avc: { format: "avc" } } : {}) });
      for (let i = 0; i < count && !failure; i++) {
        const { index } = player.drawAt(Math.min(player.total, 1000 * i / rate)), scene = player.scenes[index];
        pen.fillStyle = "#fff"; pen.fillRect(0, 0, width, total); layers.forEach(layer => pen.drawImage(layer, 0, 0, width, height));
        let x = 16; pen.textBaseline = "middle"; pen.font = `17px ${family}`;
        data.names.forEach((name, k) => { pen.fillStyle = data.colors[k]; pen.fillRect(x, 16, 13, 13); pen.fillStyle = "#1f2328"; pen.fillText(name, x + 21, 23); x += 45 + pen.measureText(name).width; });
        pen.fillStyle = "#d1d9e0"; pen.fillRect(0, height, width, 4); pen.fillStyle = "#0969da"; pen.fillRect(0, height, width * i / (count - 1), 4);
        pen.fillStyle = "#1f2328"; pen.font = `600 20px ${family}`; pen.fillText(scene.title, 16, height + 28);
        pen.fillStyle = "#59636e"; pen.font = `17px ${family}`; wrap(scene.text, width - 32).slice(0, 2).forEach((line, k) => pen.fillText(line, 16, height + 55 + 24 * k));
        const picture = new VideoFrame(stage, { timestamp: Math.round(1e6 * i / rate), duration: Math.round(1e6 / rate) });
        video.encode(picture, { keyFrame: i % (2 * rate) === 0 }); picture.close();
        while (video.encodeQueueSize > 6 && !failure) await new Promise(done => video.addEventListener("dequeue", done, { once: true }));
        if (i % 6 === 0) { progress(i / count); await pause(); }
      }
      if (!failure) await video.flush();
      if (failure) throw failure;
      video.close();
      return mp4(samples, { width, height: total, rate, codec, description });
    } finally { player.dispose(); root.remove(); }
  }

  /* ``page`` is the source of this page as it was before anything was filled in; ``say`` shows the progress. */
  return async function exportReport(content, page, say, options = {}) {
    const { animation: scenes, provenance, ...record } = content, name = slug(content.title), files = [], notes = [];
    const figures = content.records.flatMap(entry => entry.figures.map(item => ({ ...item, step: entry.name }))), font = [...document.styleSheets].flatMap(sheet => [...sheet.cssRules]).find(rule => rule instanceof CSSFontFaceRule)?.style.getPropertyValue("src").match(/url\("([^"]+)"\)/)?.[1] ?? "";
    for (const [i, item] of figures.entries()) { say(`Figures ${i + 1} of ${figures.length}`); await pause(); files.push(...await figure(item.id, item.title, item.step, font)); }
    if (scenes) {
      try {
        const video = await animation(scenes, share => say(`Animation ${Math.round(100 * share)} %`), options);
        if (video) files.push({ name: "animation.mp4", data: video }); else notes.push("The animation is missing, because this browser cannot write videos. It runs in report.html.");
      } catch (error) { notes.push(`The animation is missing (${error.message}). It runs in report.html.`); }
    }
    say("Packing"); await pause();
    files.unshift({ name: "report.html", data: page() });
    files.push(...tables(content), { name: "provenance.json", data: JSON.stringify(provenance, null, 1) }, { name: "record.json", data: JSON.stringify({ ...record, records: record.records.map(({ icon, ...entry }) => entry), icon: undefined }, null, 1) });
    files.push({ name: "README.txt", data: [`${content.title}: alignment report of MANTA ${content.environment?.MANTA ?? ""}`, `Verdict: ${content.verdict}`, "",
      "report.html       the interactive report; open it in a browser, it needs no network", ...(files.some(file => file.name === "animation.mp4") ? ["animation.mp4     the animation of all steps, 60 pictures per second"] : []),
      "figures/          every figure as SVG (vector, for editing) and PNG", "tables/           checks, settings, run times, use of the computer and the tables of the steps (CSV)",
      "provenance.json   data, steps and settings behind the result, PROV-JSON format of the W3C", "record.json       everything in the report except figures and animation", ...(notes.length ? ["", ...notes] : []), ""].join("\r\n") });
    return { name: `${name}_report.zip`, blob: await zip(files.map(file => ({ ...file, name: `${name}/${file.name}` }))), notes };
  };
})();
