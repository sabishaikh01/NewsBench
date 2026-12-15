// Precompute sphere coordinates from the equal-spaced Natural Earth land samples.
const tau = Math.PI * 2;
function sphere(rows) {
  const points = [];
  rows.forEach((row, i) => {
    const lat = Math.PI / 2 - ((i + 0.5) * Math.PI) / rows.length;
    const radius = Math.cos(lat);
    const count = Math.ceil(rows.length * 2 * radius);
    for (const j of row) {
      const lon = (tau * j) / count - Math.PI;
      points.push(radius * Math.sin(lon), Math.sin(lat), radius * Math.cos(lon));
    }
  });
  return new Float32Array(points);
}

export async function startGlobe(canvas, control, motion) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  let land;
  try {
    const response = await fetch("/assets/land.json");
    if (!response.ok) return;
    land = sphere(await response.json());
  } catch {
    return;
  } // An unavailable illustration should never block classification.
  let width,
    height,
    frame,
    previous,
    time = 0;
  let visible = true;
  let paused = motion.matches;
  const cosB = Math.cos(0.38),
    sinB = Math.sin(0.38);
  const orbitTilt = -0.21;
  const stars = [
    [0.09, 0.67, 1],
    [0.22, 0.27, 3],
    [0.39, 0.13, 1],
    [0.94, 0.31, 3.4],
    [0.82, 0.74, 1.6],
    [0.37, 0.83, 2.8],
    [0.32, 0.45, 1.4],
    [0.72, 0.16, 1],
    [0.15, 0.83, 1.6],
    [0.9, 0.56, 1.2],
  ];

  function dot(x, y, r) {
    ctx.moveTo(x + r, y);
    ctx.arc(x, y, r, 0, tau);
  }

  function draw() {
    if (!width || !height) return;
    const dark = document.documentElement.dataset.theme === "dark";
    const small = width < 240;
    const cx = width * (small ? 0.56 : 0.565);
    const cy = height * (small ? 0.49 : 0.604);
    const r = Math.min(height * 0.508, width * (small ? 0.32 : 0.29));
    const spread = Math.min(width * 0.42, r * 2.65);
    const blue = dark ? "135,171,255" : "48,95,246";
    const color = (alpha) => "rgba(" + blue + "," + alpha + ")";
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.translate(cx, cy);
    if (!small) {
      for (const [u, v, size] of stars) {
        const x = u * width - cx,
          y = v * height - cy;
        ctx.beginPath();
        if (size > 2) {
          ctx.moveTo(x - size, y);
          ctx.lineTo(x + size, y);
          ctx.moveTo(x, y - size);
          ctx.lineTo(x, y + size);
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = color(0.56);
          ctx.stroke();
        } else {
          dot(x, y, size);
          ctx.fillStyle = color(0.4);
          ctx.fill();
        }
      }
    }

    // Split orbits at the horizon so that satellites also pass behind the Earth.
    function orbit(front, outer) {
      ctx.save();
      ctx.rotate(outer ? orbitTilt : 0.255);
      const a = spread * (outer ? 1 : 0.81);
      const b = r * (outer ? 0.34 : 0.28);
      const angle = (time * (outer ? 0.3 : -0.23) + (outer ? 2.29 : 5.93)) % tau;
      ctx.beginPath();
      ctx.ellipse(0, 0, a, b, 0, front ? 0 : Math.PI, front ? Math.PI : tau);
      ctx.lineWidth = outer ? 1.15 : 0.9;
      ctx.strokeStyle = color(front ? (outer ? 0.58 : 0.34) : 0.24);
      ctx.stroke();
      if (Math.sin(angle) >= 0 === front) {
        const x = a * Math.cos(angle),
          y = b * Math.sin(angle);
        const size = Math.min(4.2, r * 0.047) * (outer ? 1 : 0.77);
        ctx.beginPath();
        dot(x, y, size * 2.25);
        ctx.fillStyle = color(0.12);
        ctx.fill();
        ctx.beginPath();
        dot(x, y, size);
        ctx.fillStyle = dark ? "#9bbcff" : "#2457ff";
        ctx.fill();
        ctx.strokeStyle = dark ? "#2c428c" : "#fff";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      ctx.restore();
    }
    orbit(false, true);
    orbit(false, false);

    ctx.save();
    ctx.rotate(0.16);
    ctx.beginPath();
    dot(0, 0, r);
    const sea = ctx.createRadialGradient(-0.4 * r, -0.63 * r, 0.02 * r, 0, 0, r);
    sea.addColorStop(0, dark ? "#203260" : "#ffffff");
    sea.addColorStop(0.67, dark ? "#1c2c53" : "#e9f1ff");
    sea.addColorStop(1, dark ? "#122042" : "#c5d7ff");
    ctx.fillStyle = sea;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = color(0.21);
    ctx.stroke();
    ctx.clip();

    const angle = 0.67 + time * 0.078;
    const ca = Math.cos(angle),
      sa = Math.sin(angle);
    const ink = ctx.createLinearGradient(0, -r, 0.44 * r, r);
    ink.addColorStop(0, dark ? "#c0d5ff" : "#89adff");
    ink.addColorStop(0.53, dark ? "#719aff" : "#2459f5");
    ink.addColorStop(1, dark ? "#3d69ed" : "#426bea");
    ctx.beginPath();
    for (let i = 0; i < land.length; i += 3) {
      const wx = land[i],
        wy = land[i + 1],
        wz = land[i + 2];
      const depth = wx * sa + wz * ca;
      const z = wy * sinB + depth * cosB;
      if (z <= 0) continue;
      const x = (wx * ca - wz * sa) * r;
      const y = (depth * sinB - wy * cosB) * r;
      dot(x, y, r * (0.003 + 0.008 * Math.sqrt(z)));
    }
    ctx.fillStyle = ink;
    ctx.fill();
    ctx.restore();
    orbit(true, false);
    orbit(true, true);
    ctx.restore();
  }

  function tick(now) {
    if (now - previous >= 40) {
      time += Math.min(80, now - previous) / 1000;
      previous = now;
      draw();
    }
    frame = requestAnimationFrame(tick);
  }
  function refresh() {
    cancelAnimationFrame(frame);
    if (!visible || document.hidden) return;
    draw();
    if (!paused) {
      previous = performance.now();
      frame = requestAnimationFrame(tick);
    }
  }
  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    refresh();
  }
  function updateMotion(value) {
    paused = value;
    control.dataset.paused = String(paused);
    control.title = paused ? "Play globe animation" : "Pause globe animation";
    control.setAttribute("aria-label", control.title);
    control
      .querySelector("use")
      .setAttribute("href", "/assets/icons.svg#" + (paused ? "play" : "pause"));
    refresh();
  }
  control.hidden = false;
  control.onclick = () => updateMotion(!paused);
  motion.addEventListener("change", () => updateMotion(motion.matches));
  new ResizeObserver(resize).observe(canvas);
  new MutationObserver(refresh).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    refresh();
  }).observe(canvas);
  document.addEventListener("visibilitychange", refresh);
  updateMotion(paused);
}
