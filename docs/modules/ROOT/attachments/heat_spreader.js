// Evaluates the polynomial T(x, z, H, R) of heat_spreader.json for the design chosen with the two sliders.
// There is no solver here: the page only multiplies and adds.
(async () => {
  const box = document.getElementById("spreader");
  if (!box) return;
  const data = await (await fetch(box.dataset.url)).json();
  const size = 1 + Math.max(...Array.from(data.powers, (d) => parseInt(d, 16)));
  const terms = data.values.map((value, k) => [value, ...Array.from(data.powers.slice(4 * k, 4 * k + 4), (d) => parseInt(d, 16))]);
  const scaled = (v, k) => (v - data.centre[k]) / data.half[k];
  const powers = (v) => { const out = [1]; for (let k = 1; k < size; k++) out.push(out[k - 1] * v); return out; };
  const value = (x, z, H, R) => {
    const p = [x, z, H, R].map((v, k) => powers(scaled(v, k)));
    return terms.reduce((sum, [c, a, b, h, r]) => sum + c * p[0][a] * p[1][b] * p[2][h] * p[3][r], 0);
  };
  const element = (id) => box.querySelector(`[data-part=${id}]`);
  const [thick, cooler, field, curve] = ["H", "R", "field", "curve"].map(element);
  const stops = [[22, 11, 57], [76, 12, 107], [125, 30, 109], [174, 48, 92], [218, 78, 60], [245, 125, 21], [251, 184, 29], [242, 242, 125]];
  const colour = (share) => {
    const s = Math.min(Math.max(share, 0), 0.9999) * (stops.length - 1), k = Math.floor(s);
    return stops[k].map((c, j) => c + (stops[k + 1][j] - c) * (s - k));
  };
  const hottest = 3.05;
  const small = document.createElement("canvas");
  small.width = 220; small.height = 60;

  function drawField(H, R) {
    // Put in H and R once; a polynomial in x and z remains.
    const ph = powers(scaled(H, 2)), pr = powers(scaled(R, 3));
    const rest = Array.from({ length: size }, () => new Float64Array(size));
    for (const [c, a, b, h, r] of terms) rest[a][b] += c * ph[h] * pr[r];
    const pen = small.getContext("2d"), image = pen.createImageData(small.width, small.height);
    for (let j = 0; j < small.height; j++) {
      const pz = powers(scaled((j + 0.5) / small.height, 1));
      const line = rest.map((row) => row.reduce((sum, c, b) => sum + c * pz[b], 0));
      for (let i = 0; i < small.width; i++) {
        const x = scaled(Math.abs((2 * (i + 0.5)) / small.width - 1), 0);
        let T = 0;
        for (let a = size - 1; a >= 0; a--) T = T * x + line[a];
        const at = 4 * ((small.height - 1 - j) * small.width + i);
        image.data.set([...colour(T / hottest), 255], at);
      }
    }
    pen.putImageData(image, 0, 0);
    const ink = getComputedStyle(box).color;
    const wide = (field.width = field.clientWidth * devicePixelRatio), high = (field.height = field.clientHeight * devicePixelRatio);
    const draw = field.getContext("2d"), u = devicePixelRatio;
    const width = Math.min(wide * 0.94, (high - 62 * u) / 0.3), left = (wide - width) / 2, thickness = (width / 2) * H;
    const base = high - 30 * u;
    draw.imageSmoothingEnabled = true;
    draw.drawImage(small, left, base - thickness, width, thickness);
    draw.strokeStyle = draw.fillStyle = ink;
    draw.font = `${12.5 * u}px system-ui, sans-serif`;
    draw.textAlign = "center";
    draw.fillRect(wide / 2 - width * 0.17, base + 3 * u, width * 0.34, 6 * u);
    draw.fillText("chip", wide / 2, base + 23 * u);
    draw.fillText("cooler", wide / 2, base - thickness - 9 * u);
  }

  function drawCurve(H, R, best, peaks) {
    const css = getComputedStyle(document.documentElement), ink = getComputedStyle(box).color;
    const accent = css.getPropertyValue("--mbx-accent").trim() || "#257de0", grid = css.getPropertyValue("--mbx-e1e1e1").trim() || "#ccc";
    const u = devicePixelRatio, wide = (curve.width = curve.clientWidth * u), high = (curve.height = curve.clientHeight * u);
    const draw = curve.getContext("2d");
    const low = Math.min(...peaks.map((p) => p[1])), top = Math.max(...peaks.map((p) => p[1])), pad = 0.12 * (top - low) + 1e-6;
    const X = (h) => 46 * u + ((h - 0.1) / 0.5) * (wide - 62 * u), Y = (t) => high - 34 * u - ((t - low + pad) / (top - low + 2 * pad)) * (high - 50 * u);
    draw.font = `${12 * u}px system-ui, sans-serif`;
    draw.lineWidth = u;
    for (const h of [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) {
      draw.strokeStyle = grid; draw.beginPath(); draw.moveTo(X(h), 10 * u); draw.lineTo(X(h), high - 34 * u); draw.stroke();
      draw.fillStyle = ink; draw.textAlign = "center"; draw.fillText(h.toFixed(1), X(h), high - 18 * u);
    }
    draw.fillText("thickness H", X(0.35), high - 3 * u);
    draw.textAlign = "right";
    for (const t of [low, top]) draw.fillText(t.toFixed(2), 40 * u, Y(t) + 4 * u);
    draw.strokeStyle = accent; draw.lineWidth = 2.5 * u; draw.beginPath();
    peaks.forEach(([h, t], k) => (k ? draw.lineTo(X(h), Y(t)) : draw.moveTo(X(h), Y(t))));
    draw.stroke();
    const dot = (h, t, fill) => { draw.beginPath(); draw.arc(X(h), Y(t), 6 * u, 0, 7); draw.fillStyle = fill; draw.fill(); draw.stroke(); };
    dot(best[0], best[1], getComputedStyle(box).backgroundColor);
    dot(H, value(0, 0, H, R), accent);
  }

  function update() {
    const H = Number(thick.value), R = Number(cooler.value);
    const peaks = Array.from({ length: 101 }, (_, k) => [0.1 + 0.005 * k, value(0, 0, 0.1 + 0.005 * k, R)]);
    const best = peaks.reduce((a, b) => (b[1] < a[1] ? b : a));
    element("H-text").textContent = H.toFixed(3);
    element("R-text").textContent = R.toFixed(2);
    element("peak").textContent = value(0, 0, H, R).toFixed(3);
    element("best").textContent = best[0].toFixed(3);
    element("best-peak").textContent = best[1].toFixed(3);
    drawField(H, R);
    drawCurve(H, R, best, peaks);
  }
  thick.addEventListener("input", update);
  cooler.addEventListener("input", update);
  element("jump").addEventListener("click", () => { thick.value = element("best").textContent; update(); });
  addEventListener("resize", update);
  new MutationObserver(update).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", update);
  box.classList.add("ready");
  update();
})();
