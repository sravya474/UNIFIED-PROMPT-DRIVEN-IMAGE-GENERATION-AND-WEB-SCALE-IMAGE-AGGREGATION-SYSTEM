// Script.js - AI Vision Studio Client Application Logic

let selectedFile = null;
let currentGeneratedImageUrl = null;
let threeScene, threeCamera, threeRenderer, particleSphere;

// Initialize Application on DOM Content Loaded
document.addEventListener("DOMContentLoaded", function() {
    initThreeJSParticles();
    initDropzone();
    loadGalleryItems();
    
    // Check initial hash route or default to home
    const initialRoute = window.location.hash.replace("#", "") || "home";
    navigateTo(initialRoute);
});

// Window resize listener for 3D canvas
window.addEventListener("resize", function() {
    if (threeCamera && threeRenderer) {
        const container = document.getElementById("three-canvas-container");
        if (container) {
            threeCamera.aspect = container.clientWidth / container.clientHeight;
            threeCamera.updateProjectionMatrix();
            threeRenderer.setSize(container.clientWidth, container.clientHeight);
        }
    }
});

/* -------------------------------------------------------------
 * 1. THREE.JS 3D PARTICLE SPHERE ANIMATION (FIG 9.1 HERO PAGE)
 * ------------------------------------------------------------- */
function initThreeJSParticles() {
    const container = document.getElementById("three-canvas-container");
    if (!container) return;

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    threeScene = new THREE.Scene();
    threeCamera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
    threeCamera.position.z = 18;

    threeRenderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    threeRenderer.setSize(width, height);
    threeRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(threeRenderer.domElement);

    // Create particle sphere geometry
    const particleCount = 1400;
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);
    const colors = new Float32Array(particleCount * 3);

    const colorCyan = new THREE.Color("#06b6d4");
    const colorBlue = new THREE.Color("#3b82f6");
    const colorIndigo = new THREE.Color("#6366f1");

    for (let i = 0; i < particleCount; i++) {
        // Spherical distribution
        const u = Math.random();
        const v = Math.random();
        const theta = u * 2.0 * Math.PI;
        const phi = Math.acos(2.0 * v - 1.0);
        const r = 8 + (Math.random() - 0.5) * 1.5;

        const x = r * Math.sin(phi) * Math.cos(theta);
        const y = r * Math.sin(phi) * Math.sin(theta);
        const z = r * Math.cos(phi);

        positions[i * 3] = x;
        positions[i * 3 + 1] = y;
        positions[i * 3 + 2] = z;

        // Color interpolation
        const mixRatio = Math.random();
        const pColor = mixRatio < 0.5 ? colorCyan.clone().lerp(colorBlue, mixRatio * 2) : colorBlue.clone().lerp(colorIndigo, (mixRatio - 0.5) * 2);

        colors[i * 3] = pColor.r;
        colors[i * 3 + 1] = pColor.g;
        colors[i * 3 + 2] = pColor.b;
    }

    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const material = new THREE.PointsMaterial({
        size: 0.18,
        vertexColors: true,
        transparent: true,
        opacity: 0.85,
        blending: THREE.AdditiveBlending
    });

    particleSphere = new THREE.Points(geometry, material);
    threeScene.add(particleSphere);

    // Animation Loop
    function animate() {
        requestAnimationFrame(animate);

        if (particleSphere) {
            particleSphere.rotation.y += 0.0025;
            particleSphere.rotation.x += 0.0012;
        }

        threeRenderer.render(threeScene, threeCamera);
    }
    animate();
}

/* -------------------------------------------------------------
 * 2. ROUTING & NAVIGATION
 * ------------------------------------------------------------- */
function navigateTo(pageId) {
    const pages = ["home", "about", "generate", "search", "gallery"];
    if (!pages.includes(pageId)) pageId = "home";

    pages.forEach(p => {
        const sec = document.getElementById(`page-${p}`);
        const navBtn = document.getElementById(`nav-${p}`);
        
        if (sec) {
            if (p === pageId) {
                sec.classList.remove("hidden");
            } else {
                sec.classList.add("hidden");
            }
        }
        
        if (navBtn) {
            if (p === pageId) {
                navBtn.classList.add("active", "bg-slate-800/60", "text-cyan-400");
                navBtn.classList.remove("text-slate-400");
            } else {
                navBtn.classList.remove("active", "bg-slate-800/60", "text-cyan-400");
                navBtn.classList.add("text-slate-400");
            }
        }
    });

    window.location.hash = pageId;
    window.scrollTo({ top: 0, behavior: "smooth" });
}

/* -------------------------------------------------------------
 * 3. TEXT-TO-IMAGE GENERATION (STABLE DIFFUSION)
 * ------------------------------------------------------------- */
function setPrompt(text) {
    const input = document.getElementById("gen-prompt-input");
    if (input) input.value = text;
}

async function generateImage() {
    const promptInput = document.getElementById("gen-prompt-input");
    const styleSelect = document.getElementById("gen-style-select");
    const btn = document.getElementById("btn-generate-image");
    
    const placeholder = document.getElementById("gen-placeholder");
    const resultImg = document.getElementById("gen-result-img");
    const spinner = document.getElementById("gen-spinner");
    const actions = document.getElementById("gen-actions");
    const statusBadge = document.getElementById("gen-status-badge");

    const prompt = promptInput.value.trim();
    if (!prompt) {
        alert("Please enter a prompt description to generate an image.");
        return;
    }

    const style = styleSelect ? styleSelect.value : "Photorealistic";

    // UI Loading state
    btn.disabled = true;
    btn.classList.add("opacity-60");
    spinner.classList.remove("hidden");
    placeholder.classList.add("hidden");
    resultImg.classList.add("hidden");
    actions.classList.add("hidden");
    statusBadge.textContent = "Synthesizing...";
    statusBadge.className = "text-xs px-2.5 py-1 rounded-md bg-cyan-950 text-cyan-400 border border-cyan-800 animate-pulse";

    try {
        const response = await fetch("/api/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: prompt, style: style })
        });

        const data = await response.json();

        if (data.success && data.data) {
            const genData = data.data;
            currentGeneratedImageUrl = genData.image_url;

            resultImg.src = genData.data_uri || genData.image_url;
            resultImg.classList.remove("hidden");
            
            document.getElementById("gen-download-link").href = genData.data_uri || genData.image_url;
            document.getElementById("gen-meta-text").textContent = `Res: ${genData.resolution} | Latency: ${genData.latency_seconds}s | Style: ${genData.style}`;
            
            actions.classList.remove("hidden");
            statusBadge.textContent = "Completed";
            statusBadge.className = "text-xs px-2.5 py-1 rounded-md bg-teal-950 text-teal-400 border border-teal-800";
        } else {
            alert("Generation failed: " + (data.error || "Unknown error"));
            statusBadge.textContent = "Failed";
            statusBadge.className = "text-xs px-2.5 py-1 rounded-md bg-rose-950 text-rose-400 border border-rose-800";
        }
    } catch (err) {
        console.error("Generate error:", err);
        alert("Error connecting to server.");
    } finally {
        btn.disabled = false;
        btn.classList.remove("opacity-60");
        spinner.classList.add("hidden");
    }
}

// Bidirectional search trigger: Search using generated image
function searchWithGeneratedImage() {
    if (!currentGeneratedImageUrl) return;

    // Fetch generated image blob and pass into upload dropzone
    fetch(currentGeneratedImageUrl)
        .then(res => res.blob())
        .then(blob => {
            const file = new File([blob], "generated_query.jpg", { type: "image/jpeg" });
            selectedFile = file;
            displayQueryImagePreview(file);
            navigateTo("search");
        })
        .catch(err => console.error("Error converting generated image to search query:", err));
}

/* -------------------------------------------------------------
 * 4. DROPZONE & IMAGE SELECTION
 * ------------------------------------------------------------- */
function initDropzone() {
    const dropzone = document.getElementById("dropzone");
    if (!dropzone) return;

    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("border-cyan-500", "bg-slate-900/80");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("border-cyan-500", "bg-slate-900/80");
        }, false);
    });

    dropzone.addEventListener("drop", e => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            handleFile(files[0]);
        }
    });
}

function handleFileSelect(event) {
    const files = event.target.files;
    if (files && files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    if (!file.type.startsWith("image/")) {
        alert("Please select a valid image file (PNG, JPG, WEBP).");
        return;
    }
    selectedFile = file;
    displayQueryImagePreview(file);
}

function displayQueryImagePreview(file) {
    const previewCard = document.getElementById("upload-preview-card");
    const canvas = document.getElementById("query-canvas");
    const btn = document.getElementById("btn-find-similar");
    const roiTags = document.getElementById("roi-tags-box");

    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    const reader = new FileReader();

    reader.onload = function(e) {
        const img = new Image();
        img.onload = function() {
            canvas.width = img.width;
            canvas.height = img.height;
            ctx.drawImage(img, 0, 0);

            previewCard.classList.remove("hidden");
            btn.disabled = false;

            roiTags.innerHTML = `
                <span class="px-2 py-0.5 rounded bg-cyan-950 text-cyan-400 border border-cyan-800">YOLOv8 Full Canvas (${img.width}x${img.height})</span>
                <span class="px-2 py-0.5 rounded bg-blue-950 text-blue-400 border border-blue-800">Ready for Embedding</span>
            `;
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

/* -------------------------------------------------------------
 * 5. IMAGE-TO-IMAGE SEMANTIC SEARCH (YOLOv8 + CLIP + FAISS)
 * ------------------------------------------------------------- */
async function executeImageSearch() {
    if (!selectedFile) {
        alert("Please upload an image first.");
        return;
    }

    const btn = document.getElementById("btn-find-similar");
    const spinner = document.getElementById("search-spinner");
    const resultsGrid = document.getElementById("results-grid");
    const latencyBadge = document.getElementById("search-latency-badge");
    
    const useYolo = document.getElementById("chk-use-yolo")?.checked ?? true;
    const topK = document.getElementById("select-topk")?.value || 6;

    btn.disabled = true;
    spinner.classList.remove("hidden");
    resultsGrid.innerHTML = "";
    latencyBadge.textContent = "Querying FAISS...";

    const formData = new FormData();
    formData.append("image", selectedFile);
    formData.append("use_yolo", useYolo ? "true" : "false");
    formData.append("top_k", topK);

    try {
        const response = await fetch("/api/search", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (data.success && data.results) {
            latencyBadge.textContent = `Latency: ${data.latency_seconds}s`;

            // Draw YOLO bounding box overlays on query image canvas if detected
            if (data.detected_objects && data.detected_objects.length > 0) {
                drawYoloBoundingBoxes(data.detected_objects);
            }

            renderSearchResults(data.results);
        } else {
            resultsGrid.innerHTML = `
                <div class="col-span-full py-12 text-center text-rose-400">
                    <i class="fas fa-triangle-exclamation text-3xl mb-2 block"></i>
                    <p class="text-sm">Search failed: ${data.error || "Unknown error"}</p>
                </div>
            `;
        }
    } catch (err) {
        console.error("Search API error:", err);
        alert("Error executing vector similarity search.");
    } finally {
        btn.disabled = false;
        spinner.classList.add("hidden");
    }
}

function drawYoloBoundingBoxes(objects) {
    const canvas = document.getElementById("query-canvas");
    const roiTags = document.getElementById("roi-tags-box");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");

    let tagsHtml = "";
    objects.forEach((obj, idx) => {
        const [x1, y1, x2, y2] = obj.box;
        const width = x2 - x1;
        const height = y2 - y1;

        // Draw bounding box rectangle
        ctx.strokeStyle = "#06b6d4";
        ctx.lineWidth = 4;
        ctx.strokeRect(x1, y1, width, height);

        // Draw label background
        const labelText = `${obj.label} ${(obj.confidence * 100).toFixed(0)}%`;
        ctx.fillStyle = "rgba(6, 182, 212, 0.9)";
        ctx.font = "bold 14px Outfit, sans-serif";
        const textWidth = ctx.measureText(labelText).width;
        ctx.fillRect(x1, Math.max(0, y1 - 24), textWidth + 12, 24);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(labelText, x1 + 6, Math.max(16, y1 - 7));

        tagsHtml += `<span class="px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-700">ROI #${idx+1}: ${labelText}</span>`;
    });

    if (roiTags) roiTags.innerHTML = tagsHtml;
}

function renderSearchResults(results) {
    const resultsGrid = document.getElementById("results-grid");
    if (!resultsGrid) return;

    if (results.length === 0) {
        resultsGrid.innerHTML = `<div class="col-span-full text-center py-12 text-slate-400">No matching images found in FAISS index.</div>`;
        return;
    }

    let html = "";
    results.forEach(item => {
        html += `
            <div class="bg-slate-950 border border-slate-800 rounded-xl overflow-hidden shadow-lg hover:border-cyan-500/50 transition-all duration-300 group gallery-card">
                <div class="relative h-44 overflow-hidden bg-slate-900">
                    <img src="${item.image_url}" alt="${item.title}" class="w-full h-full object-cover gallery-card-img">
                    <div class="absolute top-2 left-2 px-2.5 py-1 rounded-md bg-cyan-950/90 text-cyan-400 text-xs font-mono font-bold border border-cyan-800/80 shadow">
                        #${item.rank} &bull; ${item.match_score}% Match
                    </div>
                </div>

                <div class="p-3.5">
                    <div class="text-[10px] text-cyan-400 uppercase font-mono tracking-wider mb-1">${item.category}</div>
                    <h4 class="text-sm font-semibold text-slate-100 truncate mb-2">${item.title}</h4>
                    <div class="flex flex-wrap gap-1">
                        ${(item.tags || []).slice(0, 3).map(t => `<span class="text-[10px] bg-slate-900 text-slate-400 px-1.5 py-0.5 rounded border border-slate-800">#${t}</span>`).join('')}
                    </div>
                </div>
            </div>
        `;
    });

    resultsGrid.innerHTML = html;
}

/* -------------------------------------------------------------
 * 6. BENCHMARK GALLERY LOADER
 * ------------------------------------------------------------- */
async function loadGalleryItems() {
    const galleryGrid = document.getElementById("gallery-grid");
    if (!galleryGrid) return;

    try {
        const response = await fetch("/api/gallery");
        const data = await response.json();

        if (data.success && data.items) {
            let html = "";
            data.items.forEach(item => {
                html += `
                    <div onclick="selectGalleryItemAsQuery('${item.image_url}')" class="bg-slate-950 border border-slate-800 rounded-xl overflow-hidden hover:border-cyan-500 transition-all cursor-pointer group">
                        <div class="h-32 overflow-hidden bg-slate-900 relative">
                            <img src="${item.image_url}" alt="${item.title}" class="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300">
                        </div>
                        <div class="p-2 text-center">
                            <div class="text-[10px] text-cyan-400 truncate">${item.category}</div>
                            <div class="text-xs font-medium text-slate-200 truncate">${item.title}</div>
                        </div>
                    </div>
                `;
            });
            galleryGrid.innerHTML = html;
        }
    } catch (err) {
        console.error("Gallery load error:", err);
    }
}

function selectGalleryItemAsQuery(imageUrl) {
    fetch(imageUrl)
        .then(res => res.blob())
        .then(blob => {
            const file = new File([blob], "gallery_query.jpg", { type: "image/jpeg" });
            selectedFile = file;
            displayQueryImagePreview(file);
            navigateTo("search");
            executeImageSearch();
        });
}
