const $ = (id) => document.getElementById(id);

let history = [];
let imageData = null;
let recorder = null;
let audioChunks = [];
let cameraStream = null;
let lastAnswer = "";
let busy = false;

// Restore optional session token if saved in this tab.
if ($("token") && sessionStorage.getItem("medicalApiToken")) {
    $("token").value = sessionStorage.getItem("medicalApiToken");
}

// Build request headers including optional Bearer token and persistent thread ID.
function getHeaders() {
    const headers = {};
    const token = ($("token")?.value || sessionStorage.getItem("medicalApiToken") || "").trim();
    const convId = sessionStorage.getItem("medicalConversationId");

    if (token) {
        headers.Authorization = `Bearer ${token}`;
    }
    if (convId) {
        headers["X-Conversation-ID"] = convId;
    }

    return headers;
}

// Hide welcome screen once a conversation begins.
function hideWelcome() {
    if ($("welcome")) {
        $("welcome").hidden = true;
    }
}

// Reset conversation thread and restore welcome screen.
function resetConversation() {
    if (busy) return;
    history = [];
    lastAnswer = "";
    sessionStorage.removeItem("medicalConversationId");
    window.speechSynthesis?.cancel();

    const container = $("messages");
    if (container) {
        container.querySelectorAll("article.user, article.bot").forEach((node) => node.remove());
    }
    if ($("welcome")) {
        $("welcome").hidden = false;
    }
    if ($("message")) {
        $("message").value = "";
        $("message").focus();
    }
}

// Display messages safely without interpreting raw HTML.
function bubble(text, kind = "bot", sources = []) {
    hideWelcome();

    const el = document.createElement("article");
    el.className = kind;

    const content = document.createElement("div");
    content.textContent = text;
    el.appendChild(content);

    if (sources.length) {
        el.appendChild(renderSourcesBox(sources));
    }

    $("messages").appendChild(el);
    $("messages").scrollTop = $("messages").scrollHeight;

    return el;
}

function renderSourcesBox(sources) {
    const sourceBox = document.createElement("div");
    sourceBox.className = "sources";
    sourceBox.textContent = "📚 Sources";

    const list = document.createElement("ul");

    sources.slice(0, 8).forEach((source) => {
        const item = document.createElement("li");

        if (source.type === "pdf") {
            item.textContent =
                `PDF — page ${source.page ?? "unknown"}` +
                (source.score != null ? ` · relevance ${source.score}` : "");
        } else if (source.url) {
            const link = document.createElement("a");
            link.href = source.url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = source.title || source.url;
            item.appendChild(link);
        } else {
            item.textContent = source.title || "Source";
        }

        list.appendChild(item);
    });

    sourceBox.appendChild(list);
    return sourceBox;
}

// Check whether the FastAPI backend is running and configured.
async function checkConnection() {
    const status = $("status");
    const sidebarStatus = $("sidebarStatus");
    const dots = document.querySelectorAll(".status-dot");

    try {
        const response = await fetch("/api/health");
        if (!response.ok) throw new Error("Health check failed");

        const data = await response.json();
        const ready = Boolean(data.configured || (data.gemini_configured && data.pinecone_configured));

        if (ready) {
            if (status) {
                status.innerHTML = '<span class="status-dot online"></span> Connected';
                status.dataset.state = "connected";
            }
            if (sidebarStatus) sidebarStatus.textContent = "Knowledge base ready";
            dots.forEach((d) => {
                d.classList.add("online");
                d.classList.remove("offline");
            });
        } else {
            if (status) {
                status.innerHTML = '<span class="status-dot offline"></span> Check API configuration';
                status.dataset.state = "warning";
            }
            if (sidebarStatus) sidebarStatus.textContent = "Missing API keys";
        }
    } catch {
        if (status) {
            status.innerHTML = '<span class="status-dot offline"></span> Server offline';
            status.dataset.state = "offline";
        }
        if (sidebarStatus) sidebarStatus.textContent = "Server offline";
    }
}

checkConnection();
setInterval(checkConnection, 30000);

// QUICK-ACCESS & SUGGESTION CARDS, NEW/CLEAR CHAT, MOBILE MENU, SETTINGS MODAL

document.querySelectorAll("[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => {
        const promptText = btn.getAttribute("data-prompt") || "";
        if (!promptText || busy) return;
        $("message").value = promptText;
        $("sidebar")?.classList.remove("open");
        $("chatForm").requestSubmit();
    });
});

$("newChat")?.addEventListener("click", resetConversation);
$("clearChat")?.addEventListener("click", resetConversation);

$("mobileMenu")?.addEventListener("click", () => {
    $("sidebar")?.classList.toggle("open");
});

$("settingsToggle")?.addEventListener("click", () => {
    if ($("settingsModal")) $("settingsModal").hidden = false;
});

$("closeSettings")?.addEventListener("click", () => {
    if ($("settingsModal")) $("settingsModal").hidden = true;
});

$("saveSettings")?.addEventListener("click", () => {
    const val = $("token")?.value.trim() || "";
    if (val) {
        sessionStorage.setItem("medicalApiToken", val);
    } else {
        sessionStorage.removeItem("medicalApiToken");
    }
    if ($("settingsModal")) $("settingsModal").hidden = true;
});

// Submit on Enter (Shift+Enter inserts newline)
$("message")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!busy) $("chatForm").requestSubmit();
    }
});

// IMAGE UPLOAD

function setImage(file) {
    if (!file) return;

    const allowedTypes = ["image/png", "image/jpeg", "image/webp"];

    if (!allowedTypes.includes(file.type)) {
        alert("Please choose a PNG, JPEG, or WebP image.");
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        alert("Image must be smaller than 5 MB.");
        return;
    }

    const reader = new FileReader();

    reader.onload = () => {
        imageData = reader.result;
        $("thumbnail").src = imageData;
        $("preview").hidden = false;
    };

    reader.onerror = () => {
        alert("Could not read the selected image.");
    };

    reader.readAsDataURL(file);
}

$("image")?.addEventListener("change", (event) => {
    setImage(event.target.files[0]);
});

$("remove")?.addEventListener("click", () => {
    imageData = null;
    $("preview").hidden = true;
    $("thumbnail").removeAttribute("src");
    $("image").value = "";
});

// CHAT SUBMISSION

$("chatForm")?.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (busy) return;

    const message = $("message").value.trim();

    if (!message && !imageData) {
        alert("Enter a question or attach an image.");
        return;
    }

    if (!message) {
        alert("Please describe what you want to know about the image.");
        return;
    }

    busy = true;

    const previousHistory = history.slice(-8);

    bubble(message, "user");

    if (imageData) {
        const preview = document.createElement("img");
        preview.src = imageData;
        preview.alt = "Uploaded image";
        preview.style.cssText =
            "display:block;max-width:180px;max-height:180px;" +
            "object-fit:contain;margin:8px 0 0 auto;border-radius:12px;";

        const lastMessage = $("messages").lastElementChild;
        lastMessage.appendChild(preview);
    }

    $("message").value = "";
    $("send").disabled = true;

    const pending = bubble("Thinking… Checking your question and available sources.");

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                ...getHeaders(),
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                message,
                history: previousHistory,
                image_data: imageData,
            }),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || `Request failed (${response.status})`);
        }

        pending.replaceChildren();

        const answerText = document.createElement("div");
        answerText.textContent = data.answer || "No answer was returned.";
        pending.appendChild(answerText);

        if (data.sources?.length) {
            pending.appendChild(renderSourcesBox(data.sources));
        }

        lastAnswer = data.answer || "";

        history.push(
            { role: "user", content: message },
            { role: "assistant", content: lastAnswer }
        );

        history = history.slice(-10);

        if (data.conversation_id) {
            sessionStorage.setItem("medicalConversationId", data.conversation_id);
        }

        imageData = null;
        $("preview").hidden = true;
        $("thumbnail").removeAttribute("src");
        $("image").value = "";
    } catch (error) {
        pending.textContent = `⚠️ ${error.message}`;

        const hint = document.createElement("p");
        hint.className = "sources";
        hint.textContent =
            "Check that your FastAPI server is running and that " +
            "your Gemini and Pinecone settings are configured.";
        pending.appendChild(hint);
    } finally {
        busy = false;
        $("send").disabled = false;
        $("messages").scrollTop = $("messages").scrollHeight;
        $("message").focus();
    }
});

// CAMERA

$("camera")?.addEventListener("click", async () => {
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment" },
        });

        $("video").srcObject = cameraStream;
        if ($("cameraPanel")) $("cameraPanel").hidden = false;
    } catch (error) {
        alert("Camera unavailable: " + error.message);
    }
});

$("closeCamera")?.addEventListener("click", () => {
    if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
    }

    if ($("video")) $("video").srcObject = null;
    if ($("cameraPanel")) $("cameraPanel").hidden = true;
});

$("snap")?.addEventListener("click", () => {
    const video = $("video");
    const canvas = $("canvas");

    if (!video.videoWidth || !video.videoHeight) {
        alert("Camera is not ready yet.");
        return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
        (blob) => {
            if (blob) {
                setImage(new File([blob], "camera.jpg", { type: "image/jpeg" }));
            }
        },
        "image/jpeg",
        0.85
    );

    $("closeCamera")?.click();
});

// MICROPHONE / SPEECH-TO-TEXT

$("mic")?.addEventListener("click", async () => {
    if (recorder && recorder.state === "recording") {
        recorder.stop();
        $("mic").innerHTML = '♩ <span class="tool-label">Voice</span>';
        return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        alert("Audio recording is not supported in this browser.");
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        audioChunks = [];
        recorder = new MediaRecorder(stream);

        recorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        recorder.onstop = async () => {
            stream.getTracks().forEach((track) => track.stop());

            const blob = new Blob(audioChunks, {
                type: recorder.mimeType || "audio/webm",
            });

            const formData = new FormData();
            formData.append("file", blob, "voice.webm");

            $("mic").disabled = true;
            $("mic").textContent = "⏳ Transcribing…";

            try {
                const response = await fetch("/api/transcribe", {
                    method: "POST",
                    headers: getHeaders(),
                    body: formData,
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || "Transcription failed.");
                }

                $("message").value = data.text || "";
                $("message").focus();
            } catch (error) {
                alert("Voice transcription failed: " + error.message);
            } finally {
                $("mic").disabled = false;
                $("mic").innerHTML = '♩ <span class="tool-label">Voice</span>';
            }
        };

        recorder.start();
        $("mic").textContent = "⏹ Stop";
    } catch (error) {
        alert("Microphone unavailable: " + error.message);
    }
});

// TEXT-TO-SPEECH (Browser SpeechSynthesis so it works out of the box)

$("listen")?.addEventListener("click", () => {
    if (!lastAnswer) {
        alert("Ask a question first.");
        return;
    }

    if (!("speechSynthesis" in window)) {
        alert("Speech synthesis is not supported in this browser.");
        return;
    }

    if (window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        $("listen").textContent = "♫ Read answer";
        return;
    }

    const utterance = new SpeechSynthesisUtterance(lastAnswer.replace(/[#*_`]/g, ""));
    utterance.onend = () => {
        $("listen").textContent = "♫ Read answer";
    };
    utterance.onerror = () => {
        $("listen").textContent = "♫ Read answer";
    };

    $("listen").textContent = "⏹ Stop reading";
    window.speechSynthesis.speak(utterance);
});

window.addEventListener("beforeunload", () => {
    cameraStream?.getTracks().forEach((track) => track.stop());
    window.speechSynthesis?.cancel();
});
