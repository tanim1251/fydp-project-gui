/* ─── BeanGuard AI — main.js ─────────────────────────────── */

const dropZone   = document.getElementById('dropZone');
const fileInput  = document.getElementById('fileInput');
const previewBox = document.getElementById('previewBox');
const previewImg = document.getElementById('previewImg');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn   = document.getElementById('clearBtn');
const loadingBox = document.getElementById('loadingBox');

const resultPlaceholder = document.getElementById('resultPlaceholder');
const resultContent     = document.getElementById('resultContent');
const resultMain        = document.getElementById('resultMain');
const diseaseInfoCard   = document.getElementById('diseaseInfoCard');
const confidenceSection = document.getElementById('confidenceSection');
const gradcamSection    = document.getElementById('gradcamSection');
const gradcamImg        = document.getElementById('gradcamImg');

let selectedFile = null;

// ─── Drag & Drop ───────────────────────────────────────────
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && isValidImage(file)) loadPreview(file);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) loadPreview(fileInput.files[0]);
});

function isValidImage(file) {
  return ['image/jpeg','image/png','image/webp','image/bmp'].includes(file.type);
}

function loadPreview(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    dropZone.style.display = 'none';
    previewBox.style.display = 'flex';
    resetResults();
  };
  reader.readAsDataURL(file);
}

clearBtn.addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';
  previewBox.style.display = 'none';
  loadingBox.style.display = 'none';
  dropZone.style.display = 'flex';
  resetResults();
});

function resetResults() {
  resultContent.style.display = 'none';
  resultPlaceholder.style.display = 'flex';
  gradcamSection.style.display = 'none';
}

// ─── Analyze ───────────────────────────────────────────────
analyzeBtn.addEventListener('click', analyze);

async function analyze() {
  if (!selectedFile) return;

  // Show loading
  previewBox.style.display = 'none';
  loadingBox.style.display = 'flex';
  resetResults();

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch('/predict', { method: 'POST', body: formData });
    const data = await res.json();

    loadingBox.style.display = 'none';
    previewBox.style.display = 'flex';

    if (!data.success) {
      showError(data.error || 'Unknown error occurred.');
      return;
    }

    renderResults(data);
  } catch (err) {
    loadingBox.style.display = 'none';
    previewBox.style.display = 'flex';
    showError('Network error. Please check if the server is running.');
  }
}

// ─── Render Results ────────────────────────────────────────
function renderResults(data) {
  const info   = data.disease_info || {};
  const sevCol = data.severity_color || '#27ae60';
  const isHealthy = data.predicted_class.toLowerCase().includes('healthy') || data.predicted_class.toLowerCase().includes('good');

  // ── Main Result ──
  resultMain.innerHTML = `
    <div class="result-label">Diagnosis Result</div>
    <div class="result-class" style="color:${isHealthy ? '#22c55e' : '#f1f5f9'}">${info.icon || '🌿'} ${data.predicted_class}</div>
    <div class="result-badges">
      <span class="badge" style="background:${sevCol}20; color:${sevCol}; border:1px solid ${sevCol}40">${info.type || 'Unknown'}</span>
      <span class="badge" style="background:${sevCol}20; color:${sevCol}; border:1px solid ${sevCol}40">⚠ ${info.severity || 'N/A'} Risk</span>
    </div>
    <div class="result-confidence-bar">
      <div class="conf-label"><span>Confidence</span><span>${data.confidence.toFixed(1)}%</span></div>
      <div class="conf-track"><div class="conf-fill" id="confFill" style="width:0%"></div></div>
    </div>
    <div class="inference-info">⚡ Inference time: ${data.inference_time_ms} ms &nbsp;·&nbsp; Model: EfficientNetB5</div>
  `;

  setTimeout(() => {
    const fill = document.getElementById('confFill');
    if (fill) fill.style.width = data.confidence + '%';
  }, 100);

  // ── Disease Info ──
  diseaseInfoCard.innerHTML = `
    <h4>📋 About This Condition</h4>
    <p>${info.description || 'No description available.'}</p>
    <div class="info-grid">
      <div class="info-block">
        <div class="info-block-title" style="color:${sevCol}">💊 Treatment</div>
        <p>${info.treatment || 'Consult a specialist.'}</p>
      </div>
      <div class="info-block">
        <div class="info-block-title" style="color:#3b82f6">🛡️ Prevention</div>
        <p>${info.prevention || 'Practice good agricultural hygiene.'}</p>
      </div>
    </div>
  `;

  // ── Confidence Bars ──
  const colors = ['#22c55e','#3b82f6','#8b5cf6','#f59e0b','#ef4444','#06b6d4','#ec4899','#f97316'];
  const sorted = [...data.all_probs].sort((a,b) => b.confidence - a.confidence);
  confidenceSection.innerHTML = `
    <h4>📊 All Class Probabilities</h4>
    ${sorted.map((p, i) => `
      <div class="bar-row">
        <div class="bar-row-name" title="${p.class}">${p.class}</div>
        <div class="bar-track">
          <div class="bar-fill" id="barFill${i}" data-pct="${p.confidence}"
            style="width:0%; background:${colors[i % colors.length]}"></div>
        </div>
        <div class="bar-pct">${p.confidence.toFixed(1)}%</div>
      </div>
    `).join('')}
  `;

  // Animate bars
  setTimeout(() => {
    sorted.forEach((_, i) => {
      const el = document.getElementById(`barFill${i}`);
      if (el) el.style.width = el.dataset.pct + '%';
    });
  }, 150);

  // ── Show result panel ──
  resultPlaceholder.style.display = 'none';
  resultContent.style.display = 'flex';

  // ── Grad-CAM ──
  if (data.gradcam) {
    gradcamImg.src = 'data:image/png;base64,' + data.gradcam;
    gradcamSection.style.display = 'block';
    gradcamSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
}

function showError(msg) {
  resultPlaceholder.style.display = 'none';
  resultContent.style.display = 'flex';
  resultMain.innerHTML = `
    <div style="padding:1.5rem; text-align:center; color:#ef4444">
      <div style="font-size:2.5rem; margin-bottom:1rem">⚠️</div>
      <h3 style="margin-bottom:0.5rem">Analysis Failed</h3>
      <p style="color:var(--text2); font-size:0.9rem">${msg}</p>
    </div>
  `;
  diseaseInfoCard.innerHTML = '';
  confidenceSection.innerHTML = '';
}

// ─── Smooth scroll for anchor links ───────────────────────
document.querySelectorAll('a[href^="#"]').forEach(a => {
  a.addEventListener('click', e => {
    const target = document.querySelector(a.getAttribute('href'));
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: 'smooth' });
    }
  });
});
