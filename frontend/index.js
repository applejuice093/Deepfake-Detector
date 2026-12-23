// ----------------------------
// State Management
// ----------------------------
let currentTab = "home";

const files = {
    image: null,
    video: null,
    audio: null
};

// ----------------------------
// Tab Switching
// ----------------------------
function switchTab(tabName) {
    document.querySelectorAll(".nav-links a").forEach(link => {
        link.classList.remove("active");
        link.removeAttribute("aria-current");
        // Match the link's href (#image) exactly; a substring test on the
        // onclick text would also match tabs whose names contain another's.
        if (link.getAttribute("href") === `#${tabName}`) {
            link.classList.add("active");
            link.setAttribute("aria-current", "page");
        }
    });

    document.querySelectorAll(".tab-content").forEach(tab => {
        tab.classList.add("hidden");
        tab.classList.remove("show");
    });

    const selected = document.getElementById(`${tabName}-tab`);
    if (selected) {
        selected.classList.remove("hidden");
        selected.classList.add("show");
    }

    currentTab = tabName;
}

// ----------------------------
// File Handling
// ----------------------------
function setupFileHandler(type) {
    const dropZone = document.getElementById(`${type}-drop-zone`);
    const input = document.getElementById(`${type}-input`);
    const preview = document.getElementById(`${type}-preview`);

    if (!dropZone) return;

    dropZone.addEventListener("click", () => input.click());
    // The drop zone acts as a button (role="button" tabindex="0" in the
    // HTML), so let keyboard users open the file picker with Enter/Space.
    dropZone.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            input.click();
        }
    });

    dropZone.addEventListener("dragover", e => {
        e.preventDefault();
        dropZone.classList.add("drag-over");
    });

    dropZone.addEventListener("dragleave", () => {
        dropZone.classList.remove("drag-over");
    });

    dropZone.addEventListener("drop", e => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0], type, preview);
        }
    });

    input.addEventListener("change", e => {
        if (e.target.files.length) {
            handleFile(e.target.files[0], type, preview);
        }
    });
}

// Client-side size check so users get instant feedback instead of uploading
// a large file only to receive a 413. Starts at the server's default and is
// replaced by the real configured limit from /api/health once it loads.
let MAX_UPLOAD_MB = 10;

async function loadServerLimits() {
    try {
        const res = await fetch("/api/health");
        if (!res.ok) return;
        const body = await res.json();
        const mb = body?.limits?.max_upload_mb;
        if (Number.isFinite(mb) && mb > 0) {
            MAX_UPLOAD_MB = mb;
            document.querySelectorAll(".max-upload-mb").forEach(el => el.textContent = mb);
        }
    } catch (_) {
        // Backend unreachable: keep the default; /analyze will report errors.
    }
}
loadServerLimits();

// Image MIME types the backend can decode. Browsers happily drop SVG, HEIC
// or AVIF files too, which the server would only reject after uploading.
const SUPPORTED_IMAGE_TYPES = new Set([
    "image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp", "image/tiff"
]);

// Some systems report no MIME type (or a legacy alias) for perfectly normal
// images, e.g. .tif/.tiff on Windows without a TIFF codec registered. Fall back
// to the extension in that case; the server still checks the actual bytes.
const IMAGE_TYPE_ALIASES = {
    "image/jpg": "image/jpeg",
    "image/pjpeg": "image/jpeg",
    "image/x-png": "image/png",
    "image/x-bmp": "image/bmp",
    "image/x-ms-bmp": "image/bmp",
    "image/tif": "image/tiff",
    "image/x-tiff": "image/tiff"
};
const IMAGE_EXTENSION_TYPES = {
    jpg: "image/jpeg", jpeg: "image/jpeg", jpe: "image/jpeg", png: "image/png",
    webp: "image/webp", gif: "image/gif", bmp: "image/bmp", tif: "image/tiff", tiff: "image/tiff"
};

function imageMimeType(file) {
    const reported = (file.type || "").toLowerCase();
    if (reported && reported !== "application/octet-stream") {
        return IMAGE_TYPE_ALIASES[reported] || reported;
    }
    const ext = (file.name || "").split(".").pop().toLowerCase();
    return IMAGE_EXTENSION_TYPES[ext] || reported;
}

function validateFile(file, type) {
    // Drag-and-drop bypasses the input's `accept` filter, so check here too.
    const mime = type === "image" ? imageMimeType(file) : (file.type || "").toLowerCase();
    if (!mime.startsWith(`${type}/`)) {
        return `Please choose a ${type} file (got ${file.type || "unknown type"}).`;
    }
    if (type === "image" && !SUPPORTED_IMAGE_TYPES.has(mime)) {
        return `Unsupported image format (${mime}). Use JPG, PNG, WEBP, GIF, BMP or TIFF.`;
    }
    if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
        return `File is too large (max ${MAX_UPLOAD_MB} MB).`;
    }
    if (file.size === 0) {
        return "File is empty.";
    }
    return null;
}

// Remove the indicator list left over from an earlier analysis so it never
// sits next to a different image (or no image at all).
function clearIndicators(type) {
    const infoSection = document.querySelector(`#${type}-tab .info-section`);
    const old = infoSection && infoSection.querySelector(".indicators");
    if (old) old.remove();
}

function handleFile(file, type, previewEl) {
    const problem = validateFile(file, type);
    if (problem) {
        showToast(problem);
        // Clear the picker so choosing the same (rejected) file again still
        // fires a change event and shows the message again.
        const input = document.getElementById(`${type}-input`);
        if (input) input.value = "";
        return;
    }

    files[type] = file;
    clearIndicators(type);
    const oldResult = document.getElementById(`${type}-result`);
    if (oldResult) oldResult.style.display = "none";

    // Release the previous preview's blob URL so repeated uploads don't leak memory.
    if (previewEl.src.startsWith("blob:")) URL.revokeObjectURL(previewEl.src);
    const url = URL.createObjectURL(file);
    previewEl.src = url;
    previewEl.style.display = "block";

    const icon = previewEl.parentElement.querySelector("i");
    if (icon) icon.style.display = "none";

    previewEl.parentElement.querySelectorAll("p, h3")
        .forEach(el => el.style.display = "none");

    showToast(`${file.name} uploaded successfully`);
}

// ----------------------------
// Reset
// ----------------------------
function resetUpload(type) {
    files[type] = null;

    const input = document.getElementById(`${type}-input`);
    const preview = document.getElementById(`${type}-preview`);
    const resultBox = document.getElementById(`${type}-result`);
    const dropZone = document.getElementById(`${type}-drop-zone`);

    input.value = "";
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = "";
    preview.style.display = "none";

    dropZone.querySelectorAll("i, p, h3")
        .forEach(el => el.style.display = "block");

    if (resultBox) resultBox.style.display = "none";
    clearIndicators(type);

    // "IMAGE reset" read like a status code; capitalise normally instead.
    showToast(`${type[0].toUpperCase()}${type.slice(1)} upload reset`);
}

// Init handlers
setupFileHandler("image");
setupFileHandler("video");
setupFileHandler("audio");

// Turn an API error "detail" (a string, or FastAPI's list of {loc, msg}
// validation errors) into readable text; null if there is nothing usable.
function describeApiDetail(detail) {
    if (typeof detail === "string") return detail.trim() || null;
    if (Array.isArray(detail)) {
        const messages = detail
            .map(item => (item && typeof item.msg === "string" ? item.msg : null))
            .filter(Boolean);
        if (messages.length) return messages.join("; ");
    }
    return null;
}

// ----------------------------
// REAL Detection Logic
// ----------------------------
// Only image analysis exists on the backend; /analyze answers 415 for
// anything else, so say so up front instead of showing a server error.
const SUPPORTED_DETECTION = new Set(["image"]);
const ANALYZE_TIMEOUT_MS = 120000;

async function runDetection(type) {
    if (!files[type]) {
        showToast("Please upload a file first.");
        return;
    }
    if (!SUPPORTED_DETECTION.has(type)) {
        showToast(`${type[0].toUpperCase()}${type.slice(1)} detection is coming soon. Only images can be analysed for now.`);
        return;
    }

    const btn = document.getElementById(`${type}-detect-btn`);
    const resultBox = document.getElementById(`${type}-result`);
    const badge = document.getElementById(`${type}-badge`);
    const score = document.getElementById(`${type}-score`);
    const infoSection = document.querySelector(`#${type}-tab .info-section`);

    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span> Analyzing...`;
    resultBox.style.display = "block";
    score.textContent = "0%";

    const formData = new FormData();
    formData.append("file", files[type]);

    try {
        // Relative URL so it works both locally and on the Hugging Face Space.
        // The API needs no auth header; the browser sets the multipart
        // Content-Type (with boundary) itself.
        // Abort if the server never answers, so the button doesn't spin
        // forever. Generous because the first request downloads the model.
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);
        let res;
        try {
            res = await fetch("/analyze", {
                method: "POST",
                body: formData,
                signal: controller.signal
            });
        } catch (err) {
            if (err.name === "AbortError") {
                throw new Error("The server took too long to respond. Please try again.");
            }
            throw new Error("Could not reach the server. Is the backend running?");
        } finally {
            clearTimeout(timer);
        }

        if (!res.ok) {
            // Surface the API's explanation (e.g. unsupported type, too large).
            // FastAPI validation errors (422) send detail as a list of objects,
            // which used to show up as "[object Object]".
            let detail = `Request failed (${res.status})`;
            try {
                const body = await res.json();
                const message = describeApiDetail(body && body.detail);
                if (message) detail = message;
            } catch (_) { /* non-JSON error body */ }
            throw new Error(detail);
        }

        const data = await res.json();

        // ----------------------------
        // Score & Risk
        // ----------------------------
        const confidence = Number(data.overall_score);
        if (!Number.isFinite(confidence)) {
            throw new Error("The server returned an unexpected response.");
        }
        // Older/proxied responses may lack risk_level; derive it from the
        // score with the same bands as the backend (Low < 30 <= Medium < 60).
        const risk = String(data.risk_level
            || (confidence >= 60 ? "High" : confidence >= 30 ? "Medium" : "Low"));

        score.textContent = `${confidence}%`;

        if (risk.includes("High")) {
            badge.textContent = "High Risk – Possible Deepfake";
            badge.className = "result-badge result-fake";
            score.style.color = "var(--accent-red)";
        } else if (risk.includes("Medium")) {
            badge.textContent = "Medium Risk – Inconclusive";
            badge.className = "result-badge result-medium";
            score.style.color = "var(--accent-orange)";
        } else {
            badge.textContent = "Low Risk – Likely Authentic";
            badge.className = "result-badge result-real";
            score.style.color = "var(--accent-green)";
        }

        // ----------------------------
        // Indicators
        // ----------------------------
        const old = infoSection.querySelector(".indicators");
        if (old) old.remove();

        // Build with DOM APIs + textContent rather than innerHTML so API
        // values can never be interpreted as markup.
        const indicators = document.createElement("div");
        indicators.className = "indicators";

        const title = document.createElement("div");
        title.className = "section-title";
        title.textContent = "Indicators";
        indicators.appendChild(title);

        (data.indicators || []).forEach(ind => {
            const row = document.createElement("p");
            const name = document.createElement("strong");
            name.textContent = `${ind.name}:`;
            row.append(name, ` ${ind.score}%`);
            indicators.appendChild(row);
        });

        infoSection.appendChild(indicators);

        showToast("Analysis complete.");
    } catch (err) {
        console.error(err);
        showToast(err.message || "Server error. Check backend.");
        resultBox.style.display = "none";
        // A failed re-analysis must not leave the previous run's indicators behind.
        clearIndicators(type);
    } finally {
        // Always restore the button, even if rendering the result throws.
        btn.disabled = false;
        btn.innerHTML = `<span>Detect Forgery</span>`;
    }
}

// ----------------------------
// Toast Notification
// ----------------------------
let toastTimer = null;

function showToast(message) {
    const toast = document.getElementById("toast");
    toast.textContent = message;
    toast.classList.add("show");
    // Restart the timer so a new toast isn't hidden early by an older one.
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 3000);
}
