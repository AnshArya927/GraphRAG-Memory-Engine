let network = null;
let currentNodes = [];
let currentEdges = [];

function getUserId() {
  return document.getElementById("userIdInput").value.trim() || "default_user";
}

function switchTab(tab) {
  ["chat", "ingest", "search"].forEach(t => {
    document.getElementById(`content${capitalize(t)}`).classList.add("hidden");
    document.getElementById(`tab${capitalize(t)}`).className =
      "px-4 py-2 text-sm font-semibold border-b-2 border-transparent text-gray-400 hover:text-gray-200 flex items-center gap-2";
  });
  document.getElementById(`content${capitalize(tab)}`).classList.remove("hidden");
  document.getElementById(`tab${capitalize(tab)}`).className =
    "px-4 py-2 text-sm font-semibold border-b-2 border-indigo-500 text-indigo-400 flex items-center gap-2";
}

function capitalize(s) {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

// --- Agent Chat ---
async function sendAgentMessage() {
  const input = document.getElementById("agentInput");
  const msg = input.value.trim();
  if (!msg) return;

  const chatContainer = document.getElementById("chatMessages");
  // Render user message
  chatContainer.innerHTML += `
    <div class="p-3 bg-gray-800 rounded-lg border border-gray-700 text-sm">
      <span class="font-semibold text-gray-300"><i class="fa-solid fa-user mr-1 text-gray-400"></i> You:</span>
      <p class="mt-1 text-gray-100">${escapeHtml(msg)}</p>
    </div>
  `;
  input.value = "";
  chatContainer.scrollTop = chatContainer.scrollHeight;

  // Render typing indicator
  const typingId = "typing-" + Date.now();
  chatContainer.innerHTML += `
    <div id="${typingId}" class="p-3 bg-gray-800/80 rounded-lg border border-gray-700 text-sm text-indigo-400 flex items-center gap-2">
      <i class="fa-solid fa-circle-notch fa-spin"></i> Agent is reasoning and searching memory...
    </div>
  `;
  chatContainer.scrollTop = chatContainer.scrollHeight;

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: msg, user_id: getUserId() })
    });
    const data = await res.json();
    document.getElementById(typingId)?.remove();

    if (data.status === "success") {
      const agentData = data.data;
      let toolLogsHtml = "";
      if (agentData.tool_calls && agentData.tool_calls.length > 0) {
        toolLogsHtml = `
          <div class="mt-2 text-xs bg-gray-900/90 rounded p-2 border border-gray-700">
            <span class="font-bold text-indigo-400"><i class="fa-solid fa-gears mr-1"></i> Executed Tools (${agentData.tool_calls.length}):</span>
            <ul class="list-disc ml-4 mt-1 space-y-1 text-gray-400">
              ${agentData.tool_calls.map(tc => `<li><span class="text-indigo-300 font-mono">${escapeHtml(tc.tool)}</span>: ${escapeHtml(JSON.stringify(tc.args))}</li>`).join("")}
            </ul>
          </div>
        `;
      }

      chatContainer.innerHTML += `
        <div class="p-3 bg-gray-800/90 rounded-lg border border-indigo-900/50 text-sm">
          <span class="font-semibold text-indigo-400"><i class="fa-solid fa-robot mr-1"></i> Agent:</span>
          <p class="mt-1 text-gray-200 whitespace-pre-line">${escapeHtml(agentData.answer)}</p>
          ${toolLogsHtml}
        </div>
      `;
    } else {
      chatContainer.innerHTML += `<div class="p-3 bg-red-900/40 text-red-300 rounded text-sm">Error: ${escapeHtml(data.message)}</div>`;
    }
  } catch (err) {
    document.getElementById(typingId)?.remove();
    chatContainer.innerHTML += `<div class="p-3 bg-red-900/40 text-red-300 rounded text-sm">Connection error: ${err.message}</div>`;
  }
  chatContainer.scrollTop = chatContainer.scrollHeight;
  loadGraphVisualization();
}

// --- Ingestion ---
async function ingestChatText() {
  const text = document.getElementById("chatInputText").value.trim();
  if (!text) return;

  const resultBox = document.getElementById("ingestResult");
  resultBox.classList.remove("hidden");
  resultBox.textContent = "Ingesting and extracting knowledge graph...";

  try {
    const res = await fetch("/api/memory/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ statement: text, user_id: getUserId() })
    });
    const json = await res.json();
    resultBox.textContent = JSON.stringify(json, null, 2);
    document.getElementById("chatInputText").value = "";
    loadGraphVisualization();
  } catch (e) {
    resultBox.textContent = "Error: " + e.message;
  }
}

async function uploadDocument() {
  const fileInput = document.getElementById("fileUploadInput");
  if (!fileInput.files || fileInput.files.length === 0) {
    alert("Please select a file first.");
    return;
  }

  const file = fileInput.files[0];
  const formData = new FormData();
  formData.append("file", file);

  const resultBox = document.getElementById("ingestResult");
  resultBox.classList.remove("hidden");
  resultBox.textContent = `Uploading and ingesting ${file.name}...`;

  try {
    const res = await fetch(`/api/documents/upload?user_id=${getUserId()}`, {
      method: "POST",
      body: formData
    });
    const json = await res.json();
    resultBox.textContent = JSON.stringify(json, null, 2);
    fileInput.value = "";
    loadGraphVisualization();
  } catch (e) {
    resultBox.textContent = "Upload error: " + e.message;
  }
}

// --- Hybrid Search ---
async function executeHybridSearch() {
  const q = document.getElementById("searchQueryInput").value.trim();
  if (!q) return;

  const container = document.getElementById("searchResults");
  container.innerHTML = `<div class="text-xs text-indigo-400"><i class="fa-solid fa-circle-notch fa-spin"></i> Searching...</div>`;

  try {
    const res = await fetch("/api/memory/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, top_k: 5, user_id: getUserId() })
    });
    const data = await res.json();
    if (data.status === "success") {
      const d = data.data;
      let factsHtml = d.retrieved_facts.map(f => `
        <div class="p-2.5 bg-gray-900 rounded border border-gray-700 text-xs">
          <p class="text-gray-200 font-medium">${escapeHtml(f.statement)}</p>
          <div class="mt-1 flex items-center justify-between text-gray-500 text-[10px]">
            <span>${escapeHtml(f.reason || '')}</span>
            <span class="text-indigo-400 font-mono">RRF: ${f.rrf_score || 'N/A'}</span>
          </div>
        </div>
      `).join("");

      container.innerHTML = `
        <div class="text-xs text-gray-400 mb-2">Identified Entities: <span class="text-indigo-300">${d.candidate_entities.join(", ") || "None"}</span></div>
        <div class="space-y-2">${factsHtml || "<p class='text-xs text-gray-500'>No facts found.</p>"}</div>
      `;
    }
  } catch (e) {
    container.innerHTML = `<div class="text-xs text-red-400">Search error: ${e.message}</div>`;
  }
}

// --- Graph Visualization (vis-network) ---
function getNodeColor(type) {
  switch ((type || "").toUpperCase()) {
    case "PERSON": return { background: "#3b82f6", border: "#1d4ed8" };
    case "ORGANIZATION": return { background: "#10b981", border: "#047857" };
    case "TECHNOLOGY": return { background: "#f59e0b", border: "#b45309" };
    default: return { background: "#8b5cf6", border: "#6d28d9" };
  }
}

async function loadGraphVisualization() {
  try {
    const res = await fetch(`/api/graph/visualize?user_id=${getUserId()}`);
    const json = await res.json();
    if (json.status !== "success") return;

    currentNodes = json.data.nodes;
    currentEdges = json.data.edges;

    const container = document.getElementById("graph-network");
    const visNodes = currentNodes.map(n => ({
      id: n.id,
      label: n.label,
      title: `${n.label} (${n.type})\n${n.description || ''}`,
      shape: "dot",
      size: 18,
      color: getNodeColor(n.type),
      font: { color: "#f3f4f6", size: 12, face: "sans-serif" }
    }));

    const visEdges = currentEdges.map(e => ({
      id: e.id,
      from: e.source,
      to: e.target,
      label: e.label,
      arrows: "to",
      color: { color: "#6b7280", highlight: "#818cf8" },
      font: { color: "#9ca3af", size: 9, align: "middle" }
    }));

    const data = {
      nodes: new vis.DataSet(visNodes),
      edges: new vis.DataSet(visEdges)
    };

    const options = {
      physics: {
        stabilization: false,
        barnesHut: { gravitationalConstant: -3000, springLength: 95 }
      },
      interaction: { hover: true, tooltipDelay: 200 }
    };

    if (network) network.destroy();
    network = new vis.Network(container, data, options);

    network.on("click", function(params) {
      if (params.nodes.length > 0) {
        const nodeId = params.nodes[0];
        const node = currentNodes.find(n => n.id === nodeId);
        if (node) inspectNode(node);
      }
    });

  } catch (e) {
    console.error("Failed to load graph visualization", e);
  }
}

function inspectNode(node) {
  const inspector = document.getElementById("inspectorContent");
  inspector.innerHTML = `
    <div class="space-y-1.5">
      <div class="text-sm font-bold text-white flex items-center gap-2">
        <span>${escapeHtml(node.label)}</span>
        <span class="text-[10px] px-2 py-0.5 rounded bg-gray-800 text-indigo-400 border border-gray-700">${escapeHtml(node.type)}</span>
      </div>
      <p class="text-gray-400">${escapeHtml(node.description || "No description available.")}</p>
      ${node.aliases && node.aliases.length > 0 ? `<div class="text-[11px] text-gray-500">Aliases: ${escapeHtml(node.aliases.join(", "))}</div>` : ""}
    </div>
  `;
}

function refreshAll() {
  loadGraphVisualization();
}

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

window.addEventListener("DOMContentLoaded", () => {
  loadGraphVisualization();
});
