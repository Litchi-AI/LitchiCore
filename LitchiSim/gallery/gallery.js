"use strict";

// Classic scripts keep the gallery usable from a local clone via file://.
const films = window.litchiDemos;
const $ = selector => document.querySelector(selector);
const video = $("video");
const seek = $("#seek");
const dialog = $("dialog");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const guideURL = path => "https://github.com/Litchi-AI/LitchiCore/blob/main/LitchiSim/" + path;
let current;
let category = "All";
let showAll = false;

function play() {
  video.play().catch(() => {
    // Browsers can block autoplay. The play button stays available.
    if (video.error) $("#unavailable").hidden = false;
  });
}

function toggle() {
  if (video.paused) play();
  else video.pause();
}

function syncState() {
  $("#toggle use").setAttribute("href", video.paused ? "#play" : "#pause");
  for (const control of [$("#toggle"), $("#screen")]) {
    control.setAttribute("aria-label", video.paused ? "Play film" : "Pause film");
  }
}

function clock(t) {
  return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
}

video.onplay = video.onpause = syncState;
video.onloadedmetadata = () => {
  seek.max = video.duration;
  $("#duration").textContent = clock(video.duration);
};
video.ontimeupdate = () => {
  seek.value = video.currentTime;
  seek.style.setProperty("--progress", (video.currentTime / (video.duration || 1) * 100) + "%");
  $("#elapsed").textContent = clock(video.currentTime);
};
video.onerror = () => { $("#unavailable").hidden = false; };
seek.oninput = () => { video.currentTime = Number(seek.value); };
$("#toggle").onclick = $("#screen").onclick = toggle;
$("#speed").onclick = () => {
  const speeds = [1, 0.5, 0.25, 1.5, 2];
  const rate = speeds[(speeds.indexOf(video.playbackRate) + 1) % speeds.length];
  video.defaultPlaybackRate = video.playbackRate = rate;
  $("#speed").textContent = rate + "×";
};
$("#expand-view").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (document.fullscreenEnabled) $("#player").requestFullscreen();
  else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
};
$("#expand-view").hidden = !document.fullscreenEnabled && !video.webkitEnterFullscreen;

function select(row, fromGrid = false) {
  current = row;
  if ($("#title").textContent) history.replaceState(null, "", "#" + row.name);
  $("#unavailable").hidden = true;
  $("#title").textContent = row.title;
  $("#chapter").textContent = row.chapter;
  $("#description").textContent = row.description;
  $("#guide").href = guideURL(row.guide);
  $("#counter").textContent = String(films.indexOf(row) + 1).padStart(2, "0") + " / " + films.length;
  $("#duration").textContent = $("#elapsed").textContent = "0:00";
  seek.value = 0;
  seek.style.setProperty("--progress", "0%");
  video.poster = "posters/" + row.film + ".webp";
  video.src = "../media/demos/" + row.film + ".mp4";
  video.setAttribute("aria-label", row.title);
  syncState();
  if (fromGrid || !reducedMotion.matches) play();
  for (const card of document.querySelectorAll(".card")) {
    card.setAttribute("aria-current", card.dataset.name === row.name);
  }
  if (fromGrid) {
    $("#title").focus({ preventScroll: true });
    $("#feature").scrollIntoView({ behavior: reducedMotion.matches ? "instant" : "smooth" });
  }
}

function move(delta) {
  select(films[(films.indexOf(current) + delta + films.length) % films.length]);
}
$("#next").onclick = () => move(1);
$("#prev").onclick = () => move(-1);

function run(row) {
  $("#demo-title").textContent = row.title;
  $("#kind").textContent = row.category;
  $("#instructions").textContent = row.kind === "simulation_workflow"
    ? "Run these commands in the LitchiSim directory to save a recording to a fresh temporary directory."
    : "After setup, run these commands in the LitchiSim directory. See the task guide for GPU requirements and rendering options.";
  $("#commands").textContent = row.commands.join("\n");
  $("#task-doc").href = guideURL(row.guide);
  $("#config").href = guideURL(row.config);
  $("#copy-run span").textContent = "Copy commands";
  const resume = !video.paused;
  video.pause();
  dialog.onclose = () => { if (resume) play(); };
  dialog.showModal();
}
$("#run").onclick = () => run(current);
$("#close-dialog").onclick = () => dialog.close();
dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
$("#copy-run").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("#commands").textContent);
    $("#copy-run span").textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("#commands"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    $("#copy-run span").textContent = "Selected · copy manually";
  }
};

function matches(row) {
  if (category !== "All" && row.category !== category) return false;
  const normalize = text => text.toLowerCase().replace(/[-_]/g, " ");
  const words = normalize([row.name, row.title, row.category, row.chapter, row.description, row.kind].join(" ")).split(/[^a-z0-9]+/);
  return normalize($("#query").value.trim()).split(/[^a-z0-9]+/).every(prefix => words.some(word => word.startsWith(prefix)));
}

function filmCard(row) {
  const card = $("#card").content.firstElementChild.cloneNode(true);
  card.dataset.name = row.name;
  card.setAttribute("aria-current", current === row);
  card.querySelector("img").src = "posters/" + row.film + ".webp";
  card.onclick = () => select(row, true);
  return card;
}

function taskEntry(row) {
  const entry = $("#entry").content.firstElementChild.cloneNode(true);
  entry.querySelector("code").textContent = row.name;
  const watch = entry.querySelector(".watch");
  watch.setAttribute("aria-label", "Play " + row.title);
  watch.onclick = () => select(row, true);
  entry.querySelector(".launch").setAttribute("aria-label", "Run " + row.title);
  entry.querySelector(".details").onclick = entry.querySelector(".launch").onclick = () => run(row);
  return entry;
}

function render() {
  const rows = films.filter(matches);
  const cards = rows.map(row => {
    const item = showAll ? taskEntry(row) : filmCard(row);
    item.querySelector("strong").textContent = row.title;
    item.querySelector("small").textContent = row.category;
    return item;
  });
  $("#films").setAttribute("aria-pressed", !showAll);
  $("#tasks").setAttribute("aria-pressed", showAll);
  $("#results").classList.toggle("grid", !showAll);
  $("#results").replaceChildren(...cards);
  $("#status").textContent = rows.length + " results";
  $("#empty").hidden = rows.length > 0;
  if (!rows.length) {
    $("#message").textContent = "No demos match these filters.";
    $("#reset").textContent = "Clear filters";
    $("#reset").onclick = () => {
      $("#query").value = "";
      category = "All";
      render();
      $("#query").focus();
    };
  }
  for (const button of $("#filters").children) {
    button.setAttribute("aria-pressed", button.textContent === category);
  }
}

const categories = [...new Set(films.map(row => row.category))].sort();
for (const label of ["All", ...categories]) {
  const button = document.createElement("button");
  button.textContent = label;
  button.onclick = () => { category = label; render(); };
  $("#filters").append(button);
}
$("#films").onclick = () => { showAll = false; render(); };
$("#tasks").onclick = () => { showAll = true; render(); };
$("#query").oninput = render;
document.addEventListener("keydown", e => {
  if (dialog.open || e.target.tagName === "INPUT" || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "/") {
    e.preventDefault();
    $("#query").focus();
  }
});
if (location.hash === "#carton-strap") {
  history.replaceState(null, "", "#carton-knot");
} else if (location.hash === "#ego-workbench") {
  history.replaceState(null, "", "#garment-folding");
}
select(films.find(row => row.name === location.hash.slice(1)) || films[0]);
render();
