const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("question");
const chips = document.querySelectorAll("#chips button");
let busy = false;

const scrollDown = () => (chat.scrollTop = chat.scrollHeight);

function addMessage(text, who) {
  const div = document.createElement("div");
  div.className = "msg " + who;
  div.textContent = text;
  chat.appendChild(div);
  scrollDown();
  return div;
}

async function getTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const videoId = tab.url ? new URL(tab.url).searchParams.get("v") : null;
  return { tab, videoId };
}

// jump the YouTube player to the clicked time
async function seek(seconds, videoId) {
  const now = await getTab();
  if (now.videoId !== videoId) return; // user moved to another video
  chrome.scripting.executeScript({
    target: { tabId: now.tab.id },
    func: (s) => {
      const video = document.querySelector("video");
      if (video) { video.currentTime = s; video.play(); }
    },
    args: [seconds],
  });
}

// show the answer, turning every 2:05 into a button
function showAnswer(div, answer, videoId) {
  div.textContent = "";
  const clean = answer.replace(/\*\*/g, "");
  clean.split(/(\d{1,3}:\d{2})/).forEach((part, i) => {
    if (i % 2 === 0) return div.append(part);
    const [m, s] = part.split(":").map(Number);
    const btn = document.createElement("button");
    btn.className = "stamp";
    btn.textContent = "▶ " + part;
    btn.onclick = () => seek(m * 60 + s, videoId);
    div.append(btn);
  });
}

async function ask(question) {
  if (busy || !question) return;
  busy = true;
  chips.forEach((c) => (c.disabled = true));
  addMessage(question, "user");

  const reply = addMessage("", "bot");
  reply.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>'; // fixed markup only
  scrollDown();

  try {
    const { videoId } = await getTab();
    if (!videoId) throw new Error("Open a YouTube video first.");

    const res = await fetch("http://127.0.0.1:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: videoId, question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    showAnswer(reply, data.answer, videoId);
  } catch (err) {
    reply.classList.add("error");
    reply.textContent = "⚠ " + err.message;
  }

  busy = false;
  chips.forEach((c) => (c.disabled = false));
  scrollDown();
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) return;
  const question = input.value.trim();
  input.value = "";
  ask(question);
});

chips.forEach((c) => c.addEventListener("click", () => ask(c.dataset.q)));