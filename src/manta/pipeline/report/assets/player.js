"use strict";
/*
 * Player of the alignment animation (data: manta/pipeline/report/_animation.py).
 *
 * Every picture is a function of the time alone, so playing, scrubbing and stepping show the same. The displacement of all cells
 * is evaluated once per key frame and kept on the graphics card, which interpolates between the key frames. A frame therefore
 * costs a few draw calls. If a computer is still too slow for 60 frames per second, fewer cells are drawn.
 *
 * One thing changes at a time: a scene first brings in what it needs (lines, grid, fading) and takes away what the scene before
 * needed, then the cells move, then the picture rests. After the sections were centred the view stands still, except that it widens
 * for a pose far off. The displacement field runs through all its key frames in one smooth movement, without a stop between levels
 * or iterations.
 */
const createPlayer = (() => {
  const VERTEX = `
    attribute vec2 a_position; attribute vec2 a_field0; attribute vec2 a_field1; attribute vec2 a_field2; attribute vec2 a_field3; attribute float a_target; attribute float a_inside;
    uniform vec4 u_pose; uniform vec4 u_offsets; uniform vec4 u_view; uniform vec4 u_weights; uniform mediump float u_size; uniform float u_fade;
    uniform vec3 u_source; uniform vec3 u_other; varying vec4 v_color;
    void main() {
      vec2 turned = vec2(u_pose.x * a_position.x - u_pose.y * a_position.y, u_pose.y * a_position.x + u_pose.x * a_position.y) + u_pose.zw;
      vec2 moved = turned + u_weights.x * a_field0 + u_weights.y * a_field1 + u_weights.z * a_field2 + u_weights.w * a_field3;
      vec2 place = mix(moved + u_offsets.xy, a_position + u_offsets.zw, a_target);
      gl_Position = vec4((place - u_view.xy) * u_view.zw, 0.0, 1.0);
      gl_PointSize = u_size;
      v_color = vec4(mix(u_source, u_other, a_target), mix(1.0, a_inside, 0.88 * u_fade));
    }`;
  const FRAGMENT = `
    precision mediump float; varying vec4 v_color; uniform float u_size; uniform float u_alpha;
    void main() {
      float cover = u_size < 3.0 ? 1.0 : smoothstep(0.5, 0.5 - 1.0 / u_size, length(gl_PointCoord - 0.5));
      gl_FragColor = vec4(v_color.rgb, v_color.a * u_alpha * cover);
    }`;
  const LINE_FRAGMENT = `precision mediump float; varying vec4 v_color; uniform float u_alpha; void main() { gl_FragColor = vec4(v_color.rgb, u_alpha); }`;
  const ICONS = {
    play: "M7 4.5v15l12.5-7.5z", pause: "M6.5 5h4v14h-4zM13.500 5h4v14h-4z", back: "M6 5h2.500v14H6zM19 5v14L9.500 12z", next: "M15.500 5H18v14h-2.500zM5 5l9.500 7L5 19z",
    again: "M12 5V1.500L7 6l5 4.500V7a5.500 5.500 0 1 1-5.500 5.500h-2A7.500 7.500 0 1 0 12 5z", full: "M4 4h6v2H6v4H4zM14 4h6v6h-2V6h-4zM4 14h2v4h4v2H4zM18 14h2v6h-6v-2h4z",
  };
  const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[name]}"/></svg>`;
  const decode = (text, type) => { const raw = atob(text), bytes = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i); return new type(bytes.buffer); };
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = t => { t = clamp(t, 0, 1); return t * t * t * (t * (6 * t - 15) + 10); };
  const LEAD = 600, PAUSE = 250, READ = 500, HOLD = 250;                                 // ms: extras come and go; wait if none does; time to see the matches; rest at the end
  const channels = color => [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16) / 255);

  /* Cubic B-spline weights of every point (4 along x, 4 along y) and the first control point of its stencil; see manta.core.bspline. */
  function stencils(points, field) {
    const n = points.length / 2, [nx, ny] = field.shape, first = new Uint32Array(n), weights = new Float32Array(8 * n);
    for (let i = 0; i < n; i++) {
      for (let axis = 0; axis < 2; axis++) {
        const position = clamp((points[2 * i + axis] - field.origin[axis]) / field.spacing, 1, field.shape[axis] - 3 - 1e-9);
        const cell = Math.floor(position), f = position - cell, at = 8 * i + 4 * axis;
        first[i] += (cell - 1) * (axis ? 1 : ny);
        weights[at] = (1 - f) ** 3 / 6;
        weights[at + 1] = (3 * f ** 3 - 6 * f * f + 4) / 6;
        weights[at + 2] = (-3 * f ** 3 + 3 * f * f + 3 * f + 1) / 6;
        weights[at + 3] = f ** 3 / 6;
      }
    }
    return { first, weights };
  }

  /* Displacement of every point, written to the rows ``rows`` of ``out``. */
  function displace({ first, weights }, field, rows, out) {
    const c = field.values, ny = field.shape[1];
    for (let i = 0; i < first.length; i++) {
      let dx = 0, dy = 0;
      const w = 8 * i;
      for (let a = 0; a < 4; a++) {
        const wx = weights[w + a];
        let k = 2 * (first[i] + a * ny);
        for (let b = 4; b < 8; b++, k += 2) { const v = wx * weights[w + b]; dx += v * c[k]; dy += v * c[k + 1]; }
      }
      const row = rows ? rows[i] : i;
      out[2 * row] = dx; out[2 * row + 1] = dy;
    }
    return out;
  }

  const rotate = (pose, x, y) => { const c = pose.scale * Math.cos(pose.angle), s = pose.scale * Math.sin(pose.angle); return [c * x - s * y + pose.x, s * x + c * y + pose.y]; };
  const posed = (points, pose) => { const out = new Float32Array(points.length); for (let i = 0; i < points.length; i += 2) [out[i], out[i + 1]] = rotate(pose, points[i], points[i + 1]); return out; };

  /*
   * ``onTime(time, index of the scene)`` is called with every picture. For a video, ``options`` fixes the ``density`` of the pixels and
   * leaves out the ``border``; ``drawAt`` then draws a picture at once.
   */
  return function createPlayer(root, data, onTime = () => {}, options = {}) {
    root.innerHTML = `
      <div class="screen"><canvas></canvas><canvas aria-hidden="true"></canvas><div class="key"></div><div class="meter" title="Pictures drawn per second"></div></div>
      <div class="track" role="slider" tabindex="0" aria-label="Position in the animation" aria-valuemin="0"><span class="knob"></span></div>
      <div class="controls">
        <button type="button" class="main" data-do="play" aria-label="Play"></button>
        <button type="button" data-do="back" aria-label="Previous scene">${icon("back")}</button>
        <button type="button" data-do="next" aria-label="Next scene">${icon("next")}</button>
        <span class="clock"></span>
        <button type="button" data-speed="0.5">0.5×</button><button type="button" data-speed="1" aria-pressed="true">1×</button><button type="button" data-speed="2">2×</button>
        <button type="button" data-do="view" hidden>Reset view</button>
        <button type="button" data-do="full" aria-label="Full screen">${icon("full")}</button>
      </div>
      <div class="caption" aria-live="off"><b></b><p></p></div>`;
    const find = selector => root.querySelector(selector);
    const [canvas, overlay] = root.querySelectorAll("canvas"), pen = overlay.getContext("2d");
    const screen = find(".screen"), track = find(".track"), knob = find(".knob"), clock = find(".clock"), meter = find(".meter");
    const playButton = find('[data-do="play"]'), viewButton = find('[data-do="view"]');
    if (options.border === false) screen.style.border = "0";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", `Animation of the alignment of ${data.names[0]} onto ${data.names[1]}`);
    data.names.forEach((name, i) => { const entry = document.createElement("span"), dot = document.createElement("i"); dot.style.background = data.colors[i]; entry.append(dot, name); find(".key").append(entry); });

    // ------------------------------------------------------------ data
    const scenes = data.scenes, starts = [0];
    scenes.forEach(scene => starts.push(starts[starts.length - 1] + 1000 * scene.seconds));
    const total = starts[scenes.length], lastPose = data.poses[data.poses.length - 1];
    const cells = data.cells.map(set => ({ ...set, positions: decode(set.positions, Float32Array), inside: decode(set.inside, Uint8Array) }));
    const fields = data.fields.map(field => ({ ...field, values: decode(field.coefficients, Float32Array) }));
    const matches = data.matches.map(set => ({ ...set, source: decode(set.source, Float32Array), target: decode(set.target, Float32Array), accepted: decode(set.accepted, Uint8Array) }));

    // Cells of both sections in one random order, so that neither hides the other and any first part of the list is a fair sample
    const n = cells[0].n + cells[1].n, vertices = new Float32Array(4 * n), rows = [new Uint32Array(cells[0].n), new Uint32Array(cells[1].n)];
    for (let row = 0, next = [0, 0]; row < n; row++) {
      const which = next[1] >= cells[1].n || (next[0] < cells[0].n && next[0] * cells[1].n <= next[1] * cells[0].n) ? 0 : 1, set = cells[which], i = next[which]++;
      vertices.set([set.positions[2 * i], set.positions[2 * i + 1], which, set.inside[i]], 4 * row);
      rows[which][i] = row;
    }
    // Segments of the grid; NaN separates its lines
    const gridPoints = decode(data.grid.positions, Float32Array), segments = [];
    for (let i = 0; i + 3 < gridPoints.length; i += 2) if (!gridPoints.subarray(i, i + 4).some(Number.isNaN)) segments.push(...gridPoints.subarray(i, i + 4));
    const grid = new Float32Array(segments), sourceInPlace = posed(cells[0].positions, lastPose);
    const [lensX, lensY] = data.lens.centre, reach = data.lens.side, backing = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1].map((sign, i) => (i % 2 ? lensY : lensX) + sign * reach));

    // ------------------------------------------------------------ graphics card
    let gl, dots, lines, buffers, ready = 0;
    function program(fragment) {
      const made = gl.createProgram();
      for (const [type, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, text); gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
        gl.attachShader(made, shader);
      }
      ["a_position", "a_field0", "a_field1", "a_field2", "a_field3", "a_target", "a_inside"].forEach((name, i) => gl.bindAttribLocation(made, i, name));
      gl.linkProgram(made);
      if (!gl.getProgramParameter(made, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(made));
      const at = {};
      for (let i = 0; i < gl.getProgramParameter(made, gl.ACTIVE_UNIFORMS); i++) { const { name } = gl.getActiveUniform(made, i); at[name] = gl.getUniformLocation(made, name); }
      return { made, at };
    }
    const store = values => { const buffer = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, values, gl.STATIC_DRAW); return buffer; };
    const cache = new Map();
    function fieldBuffers(k) {
      if (!buffers.fields[k]) {
        const field = fields[k], key = [field.origin, field.spacing, field.shape].join();
        if (!cache.has(key)) cache.set(key, [stencils(sourceInPlace, field), stencils(grid, field)]);
        const [ofCells, ofGrid] = cache.get(key);
        buffers.fields[k] = [store(displace(ofCells, field, rows[0], new Float32Array(2 * n))), store(displace(ofGrid, field, null, new Float32Array(grid.length)))];
      }
      return buffers.fields[k];
    }
    function start() {
      gl = canvas.getContext("webgl", { alpha: false, antialias: true, powerPreference: "high-performance" });
      if (!gl) return false;
      dots = program(FRAGMENT); lines = program(LINE_FRAGMENT);
      buffers = { cells: store(vertices), grid: store(grid), backing: store(backing), fields: [] };
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.clearColor(1, 1, 1, 1);
      return true;
    }
    canvas.addEventListener("webglcontextlost", event => { event.preventDefault(); pause(); });
    canvas.addEventListener("webglcontextrestored", () => { start(); refresh(); });

    // ------------------------------------------------------------ camera
    const bounds = (sets, box = [Infinity, Infinity, -Infinity, -Infinity]) => {
      for (const { points, move } of sets) for (let i = 0; i < points.length; i += 2 * Math.ceil(points.length / 8000)) {
        const [x, y] = move(points[i], points[i + 1]);
        box = [Math.min(box[0], x), Math.min(box[1], y), Math.max(box[2], x), Math.max(box[3], y)];
      }
      return box;
    };
    const fixed = (dx, dy) => (x, y) => [x + dx, y + dy];
    const [sourceOffset, targetOffset] = data.offsets;
    const inputBox = bounds([{ points: cells[0].positions, move: fixed(...sourceOffset) }, { points: cells[1].positions, move: fixed(...targetOffset) }]);
    // Two boxes hold the overlaid sections: one for all poses close to the final one, and a wide one for candidates of the search that lie far off
    const poseBoxes = data.poses.map(pose => bounds([{ points: cells[1].positions, move: fixed(0, 0) }, { points: cells[0].positions, move: (x, y) => rotate(pose, x, y) }]));
    const union = boxes => boxes.reduce((a, b) => [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]);
    const extent = box => Math.max(box[2] - box[0], box[3] - box[1]), final = poseBoxes[poseBoxes.length - 1], far = poseBoxes.map(box => extent(union([box, final])) > 1.25 * extent(final));
    const closeBox = union(poseBoxes.filter((box, i) => !far[i])), wideBox = union(poseBoxes);
    const view = { zoom: 1, x: 0, y: 0 };
    let width = 0, height = 0, density = 1;
    const fit = ([x0, y0, x1, y1]) => ({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, scale: 0.9 * Math.min(width / (x1 - x0), (height - 40) / (y1 - y0)) });
    const lensSize = () => 0.36 * Math.min(width, height);
    /* The view goes from the sections as given to the overlaid sections, with room for the lens, while they are centred. Then it stands still; only a pose far off widens it, together with the move of the cells. */
    function camera({ centred, wide = 0 }, side = corner.right ? 1 : -1) {
      const stageBox = closeBox.map((value, i) => mix(value, wideBox[i], wide)), from = fit(inputBox), to = fit(stageBox);
      const margin = (width - (stageBox[2] - stageBox[0]) * to.scale) / 2, aside = side * clamp(lensSize() + 26 - margin, 0, Math.max(margin - 14, 0)) / to.scale;
      return { x: mix(from.x, to.x + aside, centred) + view.x, y: mix(from.y, to.y, centred) + view.y, scale: from.scale * (to.scale / from.scale) ** centred * view.zoom };
    }

    /* Place of the lens: the corner where it covers the fewest cells of the fixed section, below the names and above the scale bar. */
    let corner = { right: true, x: 0, y: 0 };
    function placeLens() {
      const chosen = { ...view };
      Object.assign(view, { zoom: 1, x: 0, y: 0 });
      const size = lensSize(), points = cells[1].positions, every = 2 * Math.ceil(points.length / 8000);
      const covered = [[true, height - size - 12], [true, 40], [false, 40], [false, height - size - 48]].map(([right, y0]) => {
        const look = camera({ centred: 1 }, right ? 1 : -1), x0 = right ? width - size - 12 : 12;
        let count = 0;
        for (let i = 0; i < points.length; i += every) {
          const px = width / 2 + (points[i] - look.x) * look.scale, py = height / 2 - (points[i + 1] - look.y) * look.scale;
          if (px > x0 && px < x0 + size && py > y0 && py < y0 + size) count++;
        }
        return { right, x: x0, y: y0, count };
      });
      corner = covered.reduce((best, next) => (next.count < best.count ? next : best));
      Object.assign(view, chosen);
    }

    // ------------------------------------------------------------ state at a time
    const sceneAt = time => { let i = scenes.length - 1; while (i > 0 && time < starts[i]) i--; return i; };
    // Extras of every scene, 0 or 1: pale tissue behind matches, grid, lens, faded cells without a counterpart. They change at the start of a scene, before anything moves
    const extras = scenes.map(scene => ({ pale: scene.matches === undefined ? 0 : 1, grid: scene.grid ? 1 : 0, lens: scene.lens ? 1 : 0, fade: scene.fade ? 1 : 0 }));
    const NONE = { pale: 0, grid: 0, lens: 0, fade: 0 }, before = i => (i ? extras[i - 1] : NONE);
    const moveStart = scenes.map((scene, i) => {
      const changed = Object.keys(NONE).some(name => extras[i][name] !== before(i)[name]) || scene.matches !== scenes[i - 1]?.matches;
      return starts[i] + (changed ? LEAD : PAUSE) + (scene.matches === undefined ? 0 : READ);
    });
    // Times at which the field passes its key frames. A run of scenes that change the field is one movement; it rests at its two ends
    const knots = [], changesField = i => scenes[i]?.field.length > 1;
    scenes.forEach((scene, i) => {
      if (!changesField(i)) return;
      const from = changesField(i - 1) ? starts[i] : moveStart[i], to = changesField(i + 1) ? starts[i + 1] : starts[i + 1] - HOLD, last = scene.field.length - 1;
      scene.field.forEach((field, k) => { if (k || !changesField(i - 1)) knots.push({ field, time: mix(from, to, k / last), rest: !k || (k === last && !changesField(i + 1)) }); });
    });
    /* Key frames of the field around a time and their weights: a cubic through the key frames whose speed has no jumps (Catmull-Rom on uneven times). */
    function fieldAt(time) {
      const still = field => ({ fields: [field, field, field, field], weights: [1, 0, 0, 0] });
      if (!knots.length) return still(scenes[0].field[0]);
      if (time <= knots[0].time) return still(knots[0].field);
      if (time >= knots[knots.length - 1].time) return still(knots[knots.length - 1].field);
      let k = 0;
      while (time >= knots[k + 1].time) k++;
      const near = [knots[Math.max(k - 1, 0)], knots[k], knots[k + 1], knots[Math.min(k + 2, knots.length - 1)]], h = near[2].time - near[1].time, s = (time - near[1].time) / h;
      const weights = [0, (1 + 2 * s) * (1 - s) ** 2, s * s * (3 - 2 * s), 0];
      for (const [middle, share] of [[1, s * (1 - s) ** 2], [2, s * s * (s - 1)]]) {        // the speed at a key frame follows from its two neighbours
        if (near[middle].rest) continue;
        const back = near[middle].time - near[middle - 1].time, ahead = near[middle + 1].time - near[middle].time, sum = back + ahead;
        weights[middle - 1] -= share * h * ahead / (back * sum);
        weights[middle] += share * h * (ahead / (back * sum) - back / (ahead * sum));
        weights[middle + 1] += share * h * back / (ahead * sum);
      }
      return { fields: near.map(knot => knot.field), weights };
    }
    function stateAt(time) {
      const index = sceneAt(time), scene = scenes[index], arrived = smooth((time - starts[index]) / LEAD), moved = smooth((time - moveStart[index]) / (starts[index + 1] - HOLD - moveStart[index]));
      const a = data.poses[scene.pose[0]], b = data.poses[scene.pose[scene.pose.length - 1]], now = name => mix(before(index)[name], extras[index][name], arrived);
      const matches = [[scenes[index - 1]?.matches, 1 - arrived], [scene.matches, arrived]].filter(([set, alpha]) => set !== undefined && alpha > 0);
      return {
        index, share: clamp((time - starts[index]) / (1000 * scene.seconds), 0, 1), ...fieldAt(time), centred: mix(scene.centred[0], scene.centred[1], moved),
        pose: { angle: mix(a.angle, b.angle, moved), x: mix(a.x, b.x, moved), y: mix(a.y, b.y, moved), scale: mix(a.scale, b.scale, moved) },
        wide: mix(far[scene.pose[0]] ? 1 : 0, far[scene.pose[scene.pose.length - 1]] ? 1 : 0, moved), matches, pale: now("pale"), fade: now("fade"), grid: now("grid"), lens: now("lens"),
      };
    }

    // ------------------------------------------------------------ drawing
    const STEPS = [1, 0.7, 0.5, 0.35, 0.25, 0.17, 0.12], quality = { step: 0, slow: STEPS.map(() => 0), good: 0, fixed: false };
    let drawn = 1;                                                                       // share of the cells in the picture; it follows the quality slowly, so that no cells pop in or out
    const palette = [...data.colors, ...data.accents].map(channels), FONT = `14px ${getComputedStyle(root).fontFamily}`;
    /* Input of the shaders: positions (with the section and the mark of every cell, if stride is not 0) and the displacements of four key frames, or none. */
    function attributes(positions, stride, fields) {
      gl.bindBuffer(gl.ARRAY_BUFFER, positions);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
      for (const i of [5, 6]) {
        if (stride) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 1, gl.FLOAT, false, stride, 4 * (i - 3)); } else { gl.disableVertexAttribArray(i); gl.vertexAttrib1f(i, i === 6 ? 1 : 0); }
      }
      for (let i = 0; i < 4; i++) {
        if (fields) { gl.bindBuffer(gl.ARRAY_BUFFER, fields[i]); gl.enableVertexAttribArray(i + 1); gl.vertexAttribPointer(i + 1, 2, gl.FLOAT, false, 0, 0); } else { gl.disableVertexAttribArray(i + 1); gl.vertexAttrib2f(i + 1, 0, 0); }
      }
    }
    /* One view on the cells. A view with an opacity below 1 (the lens while it appears) lets the picture behind it show through. */
    function drawView(state, look, left, bottom, w, h, opacity = 1) {
      gl.viewport(left * density, bottom * density, w * density, h * density);
      gl.scissor(left * density, bottom * density, w * density, h * density);
      gl.enable(gl.SCISSOR_TEST);
      const shown = state.fields.map(fieldBuffers), { pose, centred } = state, away = 1 - centred;
      const common = ({ made, at }, turned) => {
        gl.useProgram(made);
        gl.uniform4f(at.u_pose, ...(turned ? [pose.scale * Math.cos(pose.angle), pose.scale * Math.sin(pose.angle), pose.x, pose.y] : [1, 0, 0, 0]));
        gl.uniform4f(at.u_offsets, away * sourceOffset[0], away * sourceOffset[1], away * targetOffset[0], away * targetOffset[1]);
        gl.uniform4f(at.u_view, look.x, look.y, 2 * look.scale / w, 2 * look.scale / h);
        gl.uniform4f(at.u_weights, ...state.weights);
      };
      if (opacity === 1) gl.clear(gl.COLOR_BUFFER_BIT);
      else {
        common(lines, false);
        gl.uniform3f(lines.at.u_source, 1, 1, 1); gl.uniform3f(lines.at.u_other, 1, 1, 1); gl.uniform1f(lines.at.u_alpha, opacity);
        attributes(buffers.backing, 0, null);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
      common(dots, true);
      const diameter = Math.max(...cells.map(set => set.diameter)) * 0.86 / Math.sqrt(drawn);
      gl.uniform1f(dots.at.u_size, clamp(diameter * look.scale * density, 1.3 * density, 24 * density));
      gl.uniform1f(dots.at.u_fade, state.fade); gl.uniform1f(dots.at.u_alpha, opacity * (1 - 0.35 * state.grid) * (1 - 0.6 * state.pale));
      gl.uniform3f(dots.at.u_source, ...palette[0]); gl.uniform3f(dots.at.u_other, ...palette[1]);
      attributes(buffers.cells, 16, shown.map(pair => pair[0]));
      gl.drawArrays(gl.POINTS, 0, Math.round(n * drawn));
      if (state.grid > 0) {
        common(lines, false);
        gl.uniform3f(lines.at.u_source, ...palette[2]); gl.uniform3f(lines.at.u_other, ...palette[2]); gl.uniform1f(lines.at.u_alpha, 0.5 * opacity * state.grid);
        attributes(buffers.grid, 0, shown.map(pair => pair[1]));
        gl.drawArrays(gl.LINES, 0, grid.length / 2);
      }
    }
    function draw(time) {
      const state = stateAt(time), look = camera(state);
      drawView(state, look, 0, 0, width, height);
      pen.setTransform(density, 0, 0, density, 0, 0);
      pen.clearRect(0, 0, width, height);
      const toScreen = (x, y) => [width / 2 + (x - look.x) * look.scale, height / 2 - (y - look.y) * look.scale];
      for (const [which, alpha] of state.matches) {
        const set = matches[which];
        for (const accepted of [0, 1]) {
          pen.globalAlpha = alpha * (accepted ? 0.95 : 0.8); pen.strokeStyle = data.accents[accepted ? 0 : 1]; pen.lineWidth = accepted ? 2.2 : 1.4;
          pen.setLineDash(accepted ? [] : [4, 4]); pen.beginPath();
          for (let i = 0; i < set.n; i++) if (set.accepted[i] === accepted) { pen.moveTo(...toScreen(...rotate(state.pose, set.source[2 * i], set.source[2 * i + 1]))); pen.lineTo(...toScreen(set.target[2 * i], set.target[2 * i + 1])); }
          pen.stroke();
        }
        pen.setLineDash([]);
        for (const [points, color, move] of [[set.source, data.colors[0], (x, y) => rotate(state.pose, x, y)], [set.target, data.colors[1], (x, y) => [x, y]]]) {
          pen.globalAlpha = alpha; pen.fillStyle = color; pen.strokeStyle = "#fff"; pen.lineWidth = 1.5; pen.beginPath();
          for (let i = 0; i < set.n; i++) if (set.accepted[i]) { const [x, y] = toScreen(...move(points[2 * i], points[2 * i + 1])); pen.moveTo(x + 4.5, y); pen.arc(x, y, 4.5, 0, 7); }
          pen.fill(); pen.stroke();
        }
      }
      if (state.lens > 0) {                                                             // enlarged region in the corner, joined to its place by two lines
        const side = data.lens.side * look.scale, [cx, cy] = toScreen(lensX, lensY), size = lensSize(), { x: x0, y: y0 } = corner, half = side / 2;
        drawView(state, { x: lensX, y: lensY, scale: size / data.lens.side }, x0, height - y0 - size, size, size, state.lens);
        pen.globalAlpha = state.lens; pen.strokeStyle = data.accents[0]; pen.lineWidth = 1;
        pen.save(); pen.beginPath(); pen.rect(0, 0, width, height); pen.rect(x0, y0, size, size); pen.clip("evenodd");
        pen.strokeRect(cx - half, cy - half, side, side);
        pen.globalAlpha = 0.45 * state.lens; pen.beginPath();
        const slope = (x0 + size / 2 > cx) === (y0 + size / 2 > cy) ? 1 : -1;               // the two corners whose lines do not cross the frames
        for (const end of [1, -1]) { pen.moveTo(cx + end * half, cy - end * slope * half); pen.lineTo(x0 + size / 2 * (1 + end), y0 + size / 2 * (1 - end * slope)); }
        pen.stroke();
        pen.restore();
        pen.strokeRect(x0, y0, size, size);
        pen.fillStyle = "rgba(255,255,255,.88)"; pen.fillRect(x0 + 1, y0 + 1, 50, 21);
        pen.fillStyle = data.accents[0]; pen.font = FONT; pen.fillText(`× ${(size / side).toFixed(1)}`, x0 + 8, y0 + 17);
      }
      pen.globalAlpha = 1;                                                               // scale bar of 1, 2 or 5 times a power of ten
      const raw = 0.2 * width / look.scale, power = 10 ** Math.floor(Math.log10(raw)), bar = [5, 2, 1].find(k => k * power <= raw) * power;
      pen.fillStyle = data.accents[0]; pen.fillRect(16, height - 18, bar * look.scale, 2);
      pen.font = FONT; pen.fillText(bar >= 1000 ? `${bar / 1000} mm` : `${bar} µm`, 16, height - 25);
      return state;
    }

    // ------------------------------------------------------------ clock
    let time = 0, playing = false, speed = 1, last = 0, settled = 0, request = 0, shownScene = -1, intervals = [], shownClock = "";
    const seconds = value => `${Math.floor(value / 60000)}:${String(Math.floor(value / 1000) % 60).padStart(2, "0")}`;
    function show() {
      const state = draw(time), scene = scenes[state.index];
      if (state.index !== shownScene) {
        shownScene = state.index;
        find(".caption b").textContent = scene.title; find(".caption p").textContent = scene.text;
        if (playing) find(".caption").animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, easing: "ease-out" });
        bars.forEach((element, i) => element.style.setProperty("--done", i < state.index ? 1 : 0));
        track.setAttribute("aria-valuetext", scene.title);
      }
      onTime(time, state.index);
      const bar = bars[state.index], place = places[state.index];
      bar.style.setProperty("--done", state.share);
      knob.style.transform = `translateX(${place.left + state.share * place.width}px)`;
      const text = `${seconds(time)} / ${seconds(total)}`;
      if (text !== shownClock) { clock.textContent = shownClock = text; track.setAttribute("aria-valuenow", Math.round(time / 1000)); }
    }
    /*
     * Draw fewer cells if the pictures come too slowly, and more again after a while. A number of cells that was too slow twice is not
     * tried again. If even the smallest number changes nothing, the display sets the rate, and all cells are drawn. The longest tenth
     * of the intervals does not count, because a single late picture has other causes.
     */
    function adapt() {
      if (intervals.length < 40) return;
      const mean = values => 1000 * values.length / values.reduce((a, b) => a + b, 0), overall = mean(intervals), rate = mean(intervals.sort((a, b) => a - b).slice(0, 36));
      intervals = [];
      root.dataset.rate = overall.toFixed(1);
      meter.textContent = `${Math.round(overall)} fps`;
      if (quality.fixed) return;
      if (quality.first === undefined) quality.first = rate;
      if (rate < 57) {
        quality.good = 0; quality.slow[quality.step]++;
        if (quality.step < STEPS.length - 1) quality.step++;
        else if (rate < 1.1 * quality.first) { quality.step = 0; quality.fixed = true; }
      } else if (++quality.good > 6 && quality.step && quality.slow[quality.step - 1] < 2) { quality.step--; quality.good = 0; }
      root.dataset.share = STEPS[quality.step];
    }
    function tick(now) {
      request = 0;
      if (!width || !gl || gl.isContextLost()) return;
      const step = now - last, wanted = playing ? STEPS[quality.step] : 1;                 // a still picture shows all cells
      last = now;
      drawn += clamp(wanted - drawn, -Math.min(step, 100) / 900, Math.min(step, 100) / 900);
      if (playing) {
        if (step > 0 && step < 250 && now > settled) { intervals.push(step); adapt(); }
        time = Math.min(total, time + speed * clamp(step, 0, 100));
      }
      show();
      if (playing && time >= total) pause();
      if ((playing || drawn < 1) && !request) request = requestAnimationFrame(tick);
    }
    const refresh = () => { if (!request) request = requestAnimationFrame(tick); };
    function play() { if (!gl) return; if (time >= total) time = 0; playing = true; intervals = []; last = performance.now(); settled = last + 500; label(); refresh(); }
    function pause() { playing = false; meter.textContent = ""; label(); refresh(); }
    function label() { playButton.innerHTML = icon(playing ? "pause" : time >= total ? "again" : "play"); playButton.setAttribute("aria-label", playing ? "Pause" : "Play"); }
    function seek(value) { time = clamp(value, 0, total); label(); refresh(); }
    /* Go to a scene. The picture shown when stopped is its end, where the change can be seen. */
    function goto(index, atEnd = false) { index = clamp(index, 0, scenes.length - 1); seek(atEnd ? starts[index + 1] - 1 : starts[index]); }

    // ------------------------------------------------------------ controls
    const bars = scenes.map((scene, i) => {
      const element = document.createElement("div");
      element.style.flex = `${scene.seconds} 1 0`; element.title = scene.title;
      element.className = [i && scenes[i - 1].step !== scene.step ? "new-step" : "", i === scenes.length - 1 ? "last" : ""].join(" ").trim();
      track.insertBefore(element, knob);
      return element;
    });
    let places = [];
    track.setAttribute("aria-valuemax", Math.round(total / 1000));
    const pointTo = event => {
      const x = event.clientX - track.getBoundingClientRect().left;
      let i = places.findIndex(place => x < place.left + place.width + 3);
      if (i < 0) i = places.length - 1;
      seek(starts[i] + clamp((x - places[i].left) / places[i].width, 0, 1) * (starts[i + 1] - starts[i]) - (i === places.length - 1 ? 0 : 0.01));
    };
    let resume = false;
    track.addEventListener("pointerdown", event => { resume = playing; pause(); track.setPointerCapture(event.pointerId); pointTo(event); });
    track.addEventListener("pointermove", event => { if (track.hasPointerCapture(event.pointerId)) pointTo(event); });
    track.addEventListener("pointerup", () => { if (resume) play(); });
    root.addEventListener("keydown", event => {
      const actions = { ArrowLeft: () => seek(time - 500), ArrowRight: () => seek(time + 500), Home: () => seek(0), End: () => seek(total), " ": () => (playing ? pause() : play()) };
      if (!actions[event.key] || (event.key === " " && event.target.closest("button"))) return;
      event.preventDefault(); actions[event.key]();
    });
    const actions = {
      play: () => (playing ? pause() : play()), back: () => goto(time - starts[sceneAt(time)] > 600 ? sceneAt(time) : sceneAt(time) - 1), next: () => goto(sceneAt(time) + 1),
      view: () => { Object.assign(view, { zoom: 1, x: 0, y: 0 }); viewButton.hidden = true; refresh(); },
      full: () => (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.()),
    };
    find(".controls").addEventListener("click", event => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.speed) { speed = Number(button.dataset.speed); root.querySelectorAll("[data-speed]").forEach(other => other.setAttribute("aria-pressed", other === button)); } else actions[button.dataset.do]();
    });
    // Drag to move the view; Ctrl or Command and the wheel to zoom, so that the page still scrolls
    canvas.addEventListener("pointerdown", event => canvas.setPointerCapture(event.pointerId));
    canvas.addEventListener("pointermove", event => {
      if (!canvas.hasPointerCapture(event.pointerId)) return;
      const { scale } = camera(stateAt(time));
      view.x -= event.movementX / scale; view.y += event.movementY / scale; viewButton.hidden = false; refresh();
    });
    canvas.addEventListener("wheel", event => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const before = camera(stateAt(time)), box = canvas.getBoundingClientRect(), dx = event.clientX - box.left - width / 2, dy = height / 2 - (event.clientY - box.top);
      const zoom = clamp(view.zoom * Math.exp(-event.deltaY / 300), 0.5, 40), scale = before.scale * zoom / view.zoom;
      view.x += dx / before.scale - dx / scale; view.y += dy / before.scale - dy / scale; view.zoom = zoom; viewButton.hidden = false; refresh();
    }, { passive: false });

    // ------------------------------------------------------------ start
    /* Room for the longest caption, so that the page does not move when the caption changes. */
    let captionWidth = 0;
    function reserve() {
      const caption = find(".caption"), [title, text] = caption.children, shown = [title.textContent, text.textContent];
      if (caption.clientWidth === captionWidth) return;
      captionWidth = caption.clientWidth; caption.style.minHeight = "0";
      const tallest = Math.max(...scenes.map(scene => { title.textContent = scene.title; text.textContent = scene.text; return caption.offsetHeight; }));
      [title.textContent, text.textContent] = shown; caption.style.minHeight = `${tallest}px`;
    }
    label();
    if (!start()) { screen.textContent = "The animation needs WebGL, which this browser does not provide."; return null; }
    new ResizeObserver(() => {
      width = screen.clientWidth; height = screen.clientHeight; density = options.density ?? Math.min(window.devicePixelRatio || 1, 2);
      for (const element of [canvas, overlay]) { element.width = width * density; element.height = height * density; }
      const origin = track.getBoundingClientRect().left;
      placeLens(); reserve();
      places = bars.map(bar => { const box = bar.getBoundingClientRect(); return { left: box.left - origin, width: box.width }; });
      refresh();
    }).observe(screen);
    // Evaluate all fields in small portions before playing, so that no frame has to wait for one
    let wanted = !matchMedia("(prefers-reduced-motion: reduce)").matches, visible = false;
    const autoplay = () => { if (wanted && visible && ready === fields.length) { wanted = false; play(); } };
    (function prepare() { if (ready < fields.length) { fieldBuffers(ready++); setTimeout(prepare); } else { root.dataset.ready = "true"; autoplay(); } })();
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; if (visible) autoplay(); else if (playing) { pause(); wanted = true; } }, { threshold: 0.35 }).observe(screen);
    root.addEventListener("pointerdown", () => { wanted = false; });
    const player = {
      play, pause, seek, goto, sceneAt, scenes, total, quality,
      sized: () => width > 0 && ready === fields.length,
      drawAt: at => { drawn = 1; return draw(at); },
      dispose() { pause(); gl.getExtension("WEBGL_lose_context")?.loseContext(); },
      get time() { return time; },
      get playing() { return playing; },
      stateAt,
      /* Positions of the source cells at a time, in the order of the data; for tests. */
      positions(at) {
        const { pose, fields: used, weights } = stateAt(at), place = posed(cells[0].positions, pose);
        const parts = used.map(k => displace(stencils(sourceInPlace, fields[k]), fields[k], null, new Float32Array(place.length)));
        return place.map((value, i) => value + weights.reduce((sum, weight, k) => sum + weight * parts[k][i], 0));
      },
    };
    root.player = player;
    return player;
  };
})();
