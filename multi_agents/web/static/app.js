const $ = (id) => document.getElementById(id);
const steps = [...document.querySelectorAll(".pipeline li")];
let samplesByName = {};

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").className = isError ? "error" : "";
}

function fillTargets(columns) {
  $("target").innerHTML = '<option value="">Auto-detect</option>' +
    columns.map((c) => `<option>${c.replace(/[<>&"]/g, "")}</option>`).join("");
}

async function loadMeta() {
  const health = await fetch("/health").then((r) => r.json());
  $("provider").textContent = `LLM provider: ${health.llm_provider}`;
  const samples = await fetch("/api/samples").then((r) => r.json());
  for (const s of samples) {
    samplesByName[s.name] = s;
    $("sample").insertAdjacentHTML("beforeend", `<option value="${s.name}">${s.file}</option>`);
  }
}

$("file").addEventListener("change", async () => {
  const f = $("file").files[0];
  if (!f) return;
  $("sample").value = "";
  const header = (await f.slice(0, 4096).text()).split(/\r?\n/)[0];
  const sep = [",", ";", "\t"].sort((a, b) => header.split(b).length - header.split(a).length)[0];
  fillTargets(header.split(sep).map((c) => c.trim().replace(/^"|"$/g, "")));
});

$("sample").addEventListener("change", () => {
  const name = $("sample").value;
  if (!name) return;
  $("file").value = "";
  $("question").value = samplesByName[name].question || "";
  fillTargets(samplesByName[name].columns);
});

function animate() {
  let i = 0;
  steps.forEach((li) => (li.className = ""));
  steps[0].className = "running";
  return setInterval(() => {
    if (i < steps.length - 1) { steps[i].className = ""; steps[++i].className = "running"; }
  }, 700);
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("file").files[0];
  const sample = $("sample").value;
  if (!file && !sample) return setStatus("Choose a CSV file or a sample.", true);

  $("run").disabled = true;
  setStatus("Agents at work…");
  const timer = animate();
  try {
    let res;
    if (file) {
      const body = new FormData();
      body.append("file", file);
      body.append("question", $("question").value);
      body.append("target", $("target").value);
      res = await fetch("/api/analyze", { method: "POST", body });
    } else {
      res = await fetch(`/api/samples/${sample}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: $("question").value, target: $("target").value || null }),
      });
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    clearInterval(timer);
    for (const t of data.trace) {
      const li = steps.find((s) => s.dataset.agent === t.agent);
      if (li) { li.className = t.status; li.title = t.message; }
    }
    const base = `/api/reports/${data.report_id}`;
    $("report").src = `${base}/html`;
    $("open-html").href = `${base}/html`;
    $("dl-md").href = `${base}/markdown`;
    $("dl-json").href = base;
    $("result").hidden = false;
    const ms = data.trace.reduce((a, t) => a + t.duration_ms, 0);
    setStatus(`Done in ${(ms / 1000).toFixed(1)} s · ${data.narrative.headline}`);
  } catch (err) {
    clearInterval(timer);
    steps.forEach((li) => (li.className = ""));
    setStatus(err.message, true);
  } finally {
    $("run").disabled = false;
  }
});

loadMeta().catch(() => setStatus("Could not reach the API.", true));
