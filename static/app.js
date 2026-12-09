const chat = document.getElementById("chat");
const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const sendButton = document.getElementById("send");
const newChatButton = document.getElementById("new-chat");
const status = document.getElementById("status");

const welcomeTemplate = document.getElementById("welcome").cloneNode(true);

let sessionId = null;
let busy = false;


async function post(url, body = {}) {
    const response = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body)
    });

    if (!response.ok) {
        const error = new Error(`HTTP ${response.status}`);
        error.status = response.status;
        throw error;
    }

    return response.json();
}


function setBusy(value) {
    busy = value;
    sendButton.disabled = value || !sessionId;
    newChatButton.disabled = value;
    input.disabled = value || !sessionId;

    document.querySelectorAll(".suggestion").forEach(button => {
        button.disabled = value || !sessionId;
    });
}


async function startSession() {
    sessionId = null;
    setBusy(true);
    status.textContent = "מתחבר לעוזר...";

    try {
        const data = await post("/sessions");
        sessionId = data.session_id;

        chat.replaceChildren(welcomeTemplate.cloneNode(true));
        input.value = "";
        status.textContent = "";

    } catch (error) {
        status.textContent = "לא ניתן להתחבר. נסו לפתוח שיחה חדשה.";
    } finally {
        setBusy(false);
    }
}


function appendMessage(text, role, sources = []) {
    document.getElementById("welcome")?.remove();

    const message = document.createElement("div");
    message.classList.add("message", role);

    if (role === "assistant") {
        renderAnswer(message, text);
        renderSources(message, sources);
    } else {
        message.textContent = text;
    }

    chat.appendChild(message);
    chat.scrollTop = chat.scrollHeight;
}


function renderAnswer(container, text) {
    // Convert Markdown links into safe, clickable links.
    const pattern = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>]+)/g;

    let lastIndex = 0;

    for (const match of text.matchAll(pattern)) {
        container.appendChild(
            document.createTextNode(
                text.slice(lastIndex, match.index)
            )
        );

        const link = document.createElement("a");
        link.href = match[2] || match[3];
        link.textContent = match[1] || match[3];
        link.target = "_blank";
        link.rel = "noopener noreferrer";

        container.appendChild(link);

        lastIndex = match.index + match[0].length;
    }

    container.appendChild(
        document.createTextNode(text.slice(lastIndex))
    );
}


function renderSources(container, sources) {
    if (!sources || sources.length === 0) {
        return;
    }

    const section = document.createElement("div");
    section.className = "message-sources";

    const heading = document.createElement("strong");
    heading.textContent = "מקורות:";
    section.appendChild(heading);

    for (const source of sources) {
        const link = document.createElement("a");
        link.href = source.url;
        link.textContent = source.title;
        link.target = "_blank";
        link.rel = "noopener noreferrer";

        section.appendChild(link);
    }

    container.appendChild(section);
}


async function sendMessage(text) {
    text = text.trim();

    if (!text || busy || !sessionId) {
        return;
    }

    appendMessage(text, "user");
    input.value = "";

    setBusy(true);
    status.textContent = "העוזר מכין תשובה...";

    try {
        const data = await post("/chat", {
            session_id: sessionId,
            message: text
        });

        appendMessage(data.answer, "assistant", data.sources);
        status.textContent = "";

    } catch (error) {
        if (error.status === 404) {
            sessionId = null;
            status.textContent = "השיחה הסתיימה. יש לפתוח שיחה חדשה.";
        } else {
            status.textContent = "לא ניתן לקבל תשובה כרגע. נסו שוב.";
            input.value = text;
        }

    } finally {
        setBusy(false);
        input.focus();
    }
}


form.addEventListener("submit", event => {
    event.preventDefault();
    sendMessage(input.value);
});


input.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        form.requestSubmit();
    }
});


chat.addEventListener("click", event => {
    const button = event.target.closest(".suggestion");

    if (button) {
        sendMessage(button.textContent.trim());
    }
});


newChatButton.addEventListener("click", startSession);

startSession();