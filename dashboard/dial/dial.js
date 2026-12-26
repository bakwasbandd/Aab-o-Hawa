// The sky dial: a 24-hour clock with noon at the top and midnight at the bottom.
// data = { points: [{ time, day, hour, sun, past, values... }], start: index of the first hour ahead }
const SVG = "http://www.w3.org/2000/svg";

// Sky colours [top, bottom] by the height of the sun in degrees.
const SKY = [
  [-14, [7, 26, 38], [16, 57, 76]],
  [-6, [18, 48, 74], [92, 58, 96]],
  [0, [38, 72, 104], [160, 66, 66]],
  [8, [30, 92, 122], [150, 90, 52]],
  [24, [20, 92, 126], [36, 110, 124]],
];

function make(name, attributes = {}, text = null) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  return node;
}

// Degrees clockwise from the top, for an hour of the day.
const degrees = (hour) => (hour - 12) * 15;
function at(angle, radius) {
  const turn = (angle * Math.PI) / 180;
  return [radius * Math.sin(turn), -radius * Math.cos(turn)];
}
function band(from, to, inner, outer) {
  const [a, b, c, d] = [at(from, outer), at(to, outer), at(to, inner), at(from, inner)];
  return `M${a}A${outer} ${outer} 0 0 1 ${b}L${c}A${inner} ${inner} 0 0 0 ${d}Z`;
}
function skyAt(sun) {
  const last = SKY.length - 1;
  if (sun <= SKY[0][0]) return SKY[0].slice(1);
  if (sun >= SKY[last][0]) return SKY[last].slice(1);
  const next = SKY.findIndex((stop) => stop[0] > sun);
  const [low, high] = [SKY[next - 1], SKY[next]];
  const share = (sun - low[0]) / (high[0] - low[0]);
  return [1, 2].map((i) => low[i].map((v, k) => Math.round(v + share * (high[i][k] - v))));
}

function drawRing(name, points) {
  const ring = make("g", { class: `ring ${name}`, "data-ring": name });
  const add = (node, point) => {
    if (point.past) node.classList.add("past");
    ring.append(node);
  };
  if (name === "aqi") {
    for (const p of points) add(make("path", { d: band(degrees(p.hour) - 7, degrees(p.hour) + 7, 205, 222), fill: p.aqi_colour }), p);
  } else if (name === "temperature") {
    const values = points.map((p) => p.temperature);
    const [low, high] = [Math.min(...values), Math.max(...values)];
    const outline = [...points].sort((a, b) => a.hour - b.hour)
      .map((p) => at(degrees(p.hour), 160 + (36 * (p.temperature - low)) / Math.max(high - low, 1)));
    ring.append(make("circle", { r: 160, class: "line" }), make("circle", { r: 196, class: "line" }));
    // Filled between the inner circle and the line, so that the rings inside stay clear.
    const hole = "M0 -160A160 160 0 0 0 0 160A160 160 0 0 0 0 -160Z";
    ring.append(make("path", { d: `M${outline.join("L")}Z${hole}`, class: "area" }), make("path", { d: `M${outline.join("L")}Z` }));
  } else if (name === "humidity") {
    ring.append(make("circle", { r: 134, class: "line" }));
    for (const p of points) add(make("path", { d: band(degrees(p.hour) - 6, degrees(p.hour) + 6, 134, 135 + (p.humidity / 100) * 17) }), p);
  } else if (name === "rain_probability") {
    for (const p of points) {
      const angle = degrees(p.hour);
      const line = (to, kind) => {
        const [x1, y1] = at(angle, 104);
        const [x2, y2] = at(angle, to);
        return make("line", { x1, y1, x2, y2, class: kind });
      };
      add(line(126, "empty"), p);
      if (p.rain_probability >= 1) add(line(104 + (22 * p.rain_probability) / 100, "full"), p);
    }
  } else if (name === "uv_index") {
    for (const p of points) {
      if (p.uv_index < 0.1) continue;
      const [cx, cy] = at(degrees(p.hour), 93);
      add(make("circle", { cx, cy, r: 1.5 + Math.min(p.uv_index, 12) * 0.6 }), p);
    }
  } else if (name === "wind_speed") {
    for (const p of points) {
      const [x, y] = at(degrees(p.hour), 74);
      const size = 0.65 + Math.min(p.wind_speed, 40) / 40;
      // The stored direction is where the wind comes from. The arrow shows where it goes.
      add(make("path", { d: "M0 -7L4 5L0 2.4L-4 5Z", transform: `translate(${x} ${y}) rotate(${p.wind_direction + 180}) scale(${size})` }), p);
    }
  }
  return ring;
}

const ICONS = {
  aqi: (p) => make("rect", { x: 1, y: 5, width: 16, height: 8, rx: 2, fill: p.aqi_colour }),
  temperature: () => make("path", { d: "M1 13C5 13 6 5 9 5S13 13 17 13", fill: "none", stroke: "#f2a541", "stroke-width": 2 }),
  humidity: () => make("path", { d: "M2 14V8H6V14ZM7 14V5H11V14ZM12 14V7H16V14Z", fill: "#8fd3cf" }),
  rain_probability: () => make("path", { d: "M4 3V15M9 6V15M14 9V15", stroke: "#8fc4ec", "stroke-width": 3 }),
  uv_index: () => make("circle", { cx: 9, cy: 9, r: 5, fill: "#ffd98a" }),
  wind_speed: (p) => make("path", { d: "M0 -7L4 5L0 2.4L-4 5Z", fill: "#fff", transform: `translate(9 9) rotate(${p.wind_direction + 180}) scale(1.15)` }),
};
const NAMES = { aqi: "Air quality", temperature: "Temperature", humidity: "Humidity", rain_probability: "Rain", uv_index: "UV index", wind_speed: "Wind" };

export default function ({ data, parentElement }) {
  const find = (selector) => parentElement.querySelector(selector);
  const [sky, dial, list] = [find(".sky"), find(".dial"), find(".readouts")];
  const { points, start } = data;
  const byHour = new Map(points.map((p, i) => [p.hour, i]));
  let selected = start;

  // The same dial is drawn again when the data changes.
  dial.replaceChildren();
  list.replaceChildren();
  dial.append(make("circle", { r: 232, class: "disc" }));
  for (const p of points) {
    if (p.sun <= 0) continue;
    const [a, b] = [at(degrees(p.hour) - 7.5, 229), at(degrees(p.hour) + 7.5, 229)];
    dial.append(make("path", { d: `M${a}A229 229 0 0 1 ${b}`, class: "day" }));
  }
  for (let hour = 0; hour < 24; hour += 3) {
    const [x, y] = at(degrees(hour), 247);
    if (hour !== points[start].hour) dial.append(make("text", { x, y, class: "tick" }, String(hour).padStart(2, "0")));
  }
  const [nowX, nowY] = at(degrees(points[start].hour), 260);
  dial.append(make("text", { x: nowX, y: nowY, class: "now" }, data.startLabel));
  const wedge = make("path", { d: band(-7.5, 7.5, 62, 222), class: "wedge" });
  dial.append(wedge);
  for (const name of Object.keys(NAMES)) dial.append(drawRing(name, points));

  const hand = make("g", { class: "hand", tabindex: 0, role: "slider", "aria-label": "Hour shown", "aria-valuemin": 0, "aria-valuemax": points.length - 1 });
  hand.append(
    make("line", { x1: 0, y1: -60, x2: 0, y2: -224, class: "arm" }),
    make("circle", { cx: 0, cy: -229, r: 26, class: "grip" }),
    make("circle", { cx: 0, cy: -229, r: 9, class: "knob" }),
  );
  const time = make("text", { y: 4, class: "centre-time" });
  const temperature = make("text", { y: 28, class: "centre-temp" });
  dial.append(time, temperature, hand);

  const rows = {};
  for (const name of Object.keys(NAMES)) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    const icon = make("svg", { viewBox: "0 0 18 18", "aria-hidden": "true" });
    const words = document.createElement("span");
    const [label, note, value] = ["name", "note", "value"].map((kind) => {
      const span = document.createElement("span");
      span.className = kind;
      return span;
    });
    label.textContent = NAMES[name];
    words.append(label, note);
    button.append(icon, words, value);
    button.onclick = () => {
      const on = dial.dataset.focus !== name;
      if (on) dial.dataset.focus = name;
      else delete dial.dataset.focus;
      for (const [other, row] of Object.entries(rows)) row.button.setAttribute("aria-pressed", String(on && other === name));
      for (const ring of dial.querySelectorAll(".ring")) ring.classList.toggle("on", on && ring.dataset.ring === name);
    };
    const item = document.createElement("li");
    item.append(button);
    list.append(item);
    rows[name] = { button, icon, note, value };
  }

  function show(index) {
    selected = index;
    const p = points[index];
    const [top, bottom] = skyAt(p.sun);
    sky.style.setProperty("--top", `rgb(${top})`);
    sky.style.setProperty("--bottom", `rgb(${bottom})`);
    find(".stars").style.opacity = p.sun < -6 ? 0.8 : 0;
    find(".rain").style.opacity = p.rain_probability >= 20 ? 0.15 + p.rain_probability / 180 : 0;
    const turn = `rotate(${degrees(p.hour)})`;
    hand.setAttribute("transform", turn);
    wedge.setAttribute("transform", turn);
    time.textContent = p.time;
    temperature.textContent = p.temperature_text;
    find(".when").textContent = `${p.day}, ${p.time}`;
    find(".phase").textContent = p.past ? `${p.phase}. This hour has already passed.` : p.phase;
    for (const [name, row] of Object.entries(rows)) {
      row.icon.replaceChildren(ICONS[name](p));
      row.value.textContent = p[`${name}_text`];
      row.note.textContent = p[`${name}_note`];
    }
    hand.setAttribute("aria-valuenow", index);
    hand.setAttribute("aria-valuetext", `${p.day} ${p.time}. ${Object.keys(NAMES).map((n) => `${NAMES[n]} ${p[`${n}_text`]}`).join(", ")}`);
  }

  function fromPointer(event) {
    const box = dial.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2];
    if (Math.hypot(x, y) < box.width * 0.08) return;
    const angle = (Math.atan2(x, -y) * 180) / Math.PI;
    const index = byHour.get((((Math.round(angle / 15) + 12) % 24) + 24) % 24);
    if (index !== undefined && index !== selected) show(index);
  }
  let dragging = false;
  dial.onclick = fromPointer;
  hand.onpointerdown = (event) => {
    dragging = true;
    hand.setPointerCapture(event.pointerId);
  };
  hand.onpointermove = (event) => dragging && fromPointer(event);
  hand.onpointerup = hand.onpointercancel = () => (dragging = false);
  hand.onkeydown = (event) => {
    const last = points.length - 1;
    const steps = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 6, PageDown: -6 };
    let index = selected + (steps[event.key] ?? 0);
    if (event.key === "Home") index = 0;
    else if (event.key === "End") index = last;
    else if (!(event.key in steps)) return;
    event.preventDefault();
    show(Math.max(0, Math.min(last, index)));
  };
  show(selected);
}
