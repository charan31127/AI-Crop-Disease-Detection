const ring = document.querySelector(".ring-fill");

if (ring) {
    const healthy = Number(ring.dataset.healthy);
    const disease = Number(ring.dataset.disease);
    const total = healthy + disease;
    const context = ring.getContext("2d");

    if (total && context) {
        const start = -Math.PI / 2;
        const boundary = start + (healthy / total) * 2 * Math.PI;
        const end = start + 2 * Math.PI;
        context.lineWidth = 18;

        function arc(from, to, color) {
            if (from === to) return;
            context.beginPath();
            context.strokeStyle = color;
            context.arc(112, 112, 103, from, to);
            context.stroke();
        }

        arc(start, boundary, "#3a875e");
        arc(boundary, end, "#e0ac6c");
    }
}

const form = document.querySelector("#upload-form");

if (form && window.XMLHttpRequest && window.FormData) {
    document.documentElement.classList.add("js");

    const dropZone = document.querySelector("#drop-zone");
    const fileInput = document.querySelector("#leaf-file");
    const preview = document.querySelector("#preview");
    const placeholder = document.querySelector("#upload-placeholder");
    const filename = document.querySelector("#file-name");
    const error = document.querySelector("#upload-error");
    const progressWrapper = document.querySelector("#upload-progress");
    const progress = document.querySelector("#progress-bar");
    const status = document.querySelector("#upload-status");
    const button = document.querySelector("#analyze-button");
    const maxBytes = Number(form.dataset.maxBytes);
    let previewUrl;
    let busy = false;

    function showError(message = "") {
        error.textContent = message;
        error.hidden = !message;
    }

    function validate(file) {
        if (!file) return "Choose a leaf image first.";
        if (!/\.(jpe?g|png)$/i.test(file.name)) return "Choose a JPG, JPEG, or PNG image.";
        if (file.size > maxBytes) return "The image exceeds the 5 MB limit.";
        if (!file.size) return "The selected image is empty.";
        return "";
    }

    function showPreview(file) {
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        preview.removeAttribute("src");
        preview.hidden = true;
        placeholder.hidden = false;
        filename.textContent = "";

        if (!file) return;
        const issue = validate(file);
        showError(issue);
        if (issue) {
            fileInput.value = "";
            return;
        }
        previewUrl = URL.createObjectURL(file);
        preview.src = previewUrl;
        filename.textContent = file.name;
    }

    preview.addEventListener("load", () => {
        preview.hidden = false;
        placeholder.hidden = true;
    });
    preview.addEventListener("error", () => {
        preview.hidden = true;
        placeholder.hidden = false;
        showError("Preview unavailable. Choose another image or submit it for server validation.");
    });
    fileInput.addEventListener("change", () => {
        showError();
        showPreview(fileInput.files[0]);
    });
    dropZone.addEventListener("dragover", (event) => {
        event.preventDefault();
        event.dataTransfer.dropEffect = busy ? "none" : "copy";
        if (!busy) dropZone.classList.add("dragging");
    });
    dropZone.addEventListener("dragleave", (event) => {
        if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
    });
    dropZone.addEventListener("drop", (event) => {
        event.preventDefault();
        dropZone.classList.remove("dragging");
        if (busy) return;
        if (event.dataTransfer.files.length !== 1) {
            showError("Drop one image at a time.");
            return;
        }
        try {
            fileInput.files = event.dataTransfer.files;
            showPreview(fileInput.files[0]);
        } catch {
            showError("Use Browse image to select the file on this browser.");
        }
    });

    function setBusy(active) {
        busy = active;
        button.disabled = active;
        fileInput.disabled = active;
        progressWrapper.hidden = !active;
        dropZone.setAttribute("aria-busy", String(active));
        if (!active) status.textContent = "";
    }

    form.addEventListener("submit", (event) => {
        event.preventDefault();
        if (busy) return;

        const issue = validate(fileInput.files[0]);
        showError(issue);
        if (issue) return;

        const data = new FormData(form);
        const xhr = new XMLHttpRequest();
        xhr.open("POST", form.action);
        xhr.setRequestHeader("X-CropLens-Upload", "1");
        xhr.responseType = "json";
        xhr.timeout = 180000;
        setBusy(true);
        status.textContent = "Uploading image…";
        progress.value = 0;

        xhr.upload.addEventListener("progress", (event) => {
            if (event.lengthComputable) progress.value = 100 * event.loaded / event.total;
        });
        xhr.upload.addEventListener("load", () => {
            progress.removeAttribute("value");
            status.textContent = "Analyzing leaf… The first analysis may take longer while the model loads.";
        });
        xhr.addEventListener("load", () => {
            if (xhr.status === 201 && xhr.response?.url) {
                status.textContent = "Opening your result…";
                window.location.assign(xhr.response.url);
                return;
            }
            setBusy(false);
            showError(xhr.response?.error || "The analysis could not be completed. Please try again.");
        });
        xhr.addEventListener("error", () => {
            setBusy(false);
            showError("The connection was interrupted. Check History before trying again.");
        });
        xhr.addEventListener("timeout", () => {
            setBusy(false);
            showError("The request timed out. Check History for a completed result before retrying.");
        });
        xhr.send(data);
    });

    window.addEventListener("pageshow", () => setBusy(false));
}

const directory = document.querySelector(".directory-list");
const currentCategory = directory?.querySelector('[aria-current="true"]');

if (currentCategory) {
    const listBounds = directory.getBoundingClientRect();
    const categoryBounds = currentCategory.getBoundingClientRect();
    if (categoryBounds.bottom > listBounds.bottom || categoryBounds.top < listBounds.top) {
        directory.scrollTop += categoryBounds.top - listBounds.top - 32;
    }
}
