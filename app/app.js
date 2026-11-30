// Logika Frontend Image Analytics Studio
let currentRawFile = null;
let movingRawFile = false;
let selectedPhoto = null;
let readyPhoto = null;
let originalPreviewUrl = null;
let trainPollInterval = null;
let modelRevision = 0;
let processingRevision = 0;
const modelPicker = document.getElementById('active-model');

function setStageBadge(id, state, label) {
    const badge = document.getElementById(id);
    badge.className = `badge-status ${state}`;
    badge.textContent = label;
}

function clearModelResults() {
    modelRevision++;
    setStageBadge('eval-badge', 'idle', 'Belum diuji');
    document.getElementById('eval-status').textContent = '';
    document.getElementById('eval-result-container').style.display = 'none';
    document.getElementById('eval-empty-placeholder').style.display = '';
    clearCameraResult();
}

function updateModelPicker(models, preferred) {
    const previous = modelPicker.value;
    modelPicker.replaceChildren(...models.map(name => new Option(`${name}.pt`, name)));
    if (!models.length) modelPicker.add(new Option('Belum ada model', ''));
    const selected = models.includes(preferred) ? preferred : previous;
    if (models.includes(selected)) modelPicker.value = selected;
    modelPicker.disabled = !models.length;
    if (modelPicker.value !== previous) clearModelResults();
}

function modelUrl(endpoint) {
    return `${endpoint}?${new URLSearchParams({model: modelPicker.value})}`;
}

modelPicker.addEventListener('change', clearModelResults);

function switchTab(tabId) {
    for (const button of document.querySelectorAll('.tab-btn')) {
        const selected = button.dataset.tab === tabId;
        button.classList.toggle('active', selected);
        if (selected) {
            button.setAttribute('aria-current', 'page');
            document.getElementById('view-title').textContent = button.querySelector('.nav-label').textContent;
            const config = button.closest('.config-nav');
            document.getElementById('view-parent').hidden = !config;
            if (config) config.open = true;
        } else {
            button.removeAttribute('aria-current');
        }
    }

    for (const panel of document.querySelectorAll('.tab-content')) {
        panel.classList.toggle('active', panel.id === tabId);
    }

    if (tabId === 'tab-dataset') {
        fetchNextRaw();
        fetchStatus();
    } else if (tabId === 'tab-workflow') {
        loadProcessingImages();
    }
}

// ----------------------------------------
// STATUS & METADATA
// ----------------------------------------
async function fetchStatus() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();

        const hardware = document.getElementById('device-label');
        hardware.textContent = data.device === 'cpu' ? 'CPU' : 'GPU';
        hardware.title = data.device.toUpperCase();
        const total = Object.values(data.labeled_counts).reduce((sum, count) => sum + count, 0);
        document.getElementById('summary-labeled').textContent = total.toLocaleString('id-ID');
        document.getElementById('summary-classes').textContent = data.classes.length.toLocaleString('id-ID');
        document.getElementById('summary-raw').textContent = data.raw_count.toLocaleString('id-ID');
        updateModelPicker(data.models);

        // Update daftar kelas pada tombol pelabelan
        renderClassButtons(data.classes);
        renderLabeledStats(data.labeled_counts, total);
        renderTrainingStatus(data.training);
        if (data.training.status === 'running' && !trainPollInterval) {
            trainPollInterval = setInterval(pollTrainingStatus, 1000);
        }

    } catch (e) {
        console.error("Gagal mengambil status:", e);
    }
}

function escapeHtml(value) {
    const element = document.createElement('span');
    element.textContent = value;
    return element.innerHTML;
}

function renderClassButtons(classes) {
    const container = document.getElementById('class-buttons-container');
    container.innerHTML = '';

    if (!classes || classes.length === 0) {
        container.innerHTML = '<p style="color:var(--text-dim); grid-column:span 2;">Folder kelas berlabel belum ditemukan.</p>';
        return;
    }

    classes.forEach((cls, idx) => {
        const btn = document.createElement('button');
        btn.className = 'btn btn-cls-action';
        btn.onclick = () => labelCurrentFile(cls);
        btn.innerHTML = `
            <strong>${escapeHtml(cls.replaceAll('_', ' '))}</strong>
            ${idx < 9 ? `<kbd>${idx + 1}</kbd>` : ''}
        `;
        container.appendChild(btn);
    });
}

function renderLabeledStats(counts, total) {
    const box = document.getElementById('labeled-stats-list');
    box.innerHTML = '';
    if (!counts || Object.keys(counts).length === 0) {
        box.textContent = 'Belum ada citra berlabel.';
        return;
    }

    let html = '<ul>';
    for (const [cls, n] of Object.entries(counts)) {
        const share = total ? (n / total * 100).toFixed(1) : 0;
        html += `<li>
            <div class="stats-line"><b>${escapeHtml(cls.replaceAll('_', ' '))}</b><span>${n} citra</span></div>
            <span class="stats-track" aria-hidden="true"><span class="stats-fill" style="width:${share}%"></span></span>
        </li>`;
    }
    html += '</ul>';
    box.innerHTML = html;
}

// ----------------------------------------
// TAB 1: PELABELAN DATA
// ----------------------------------------
async function fetchNextRaw() {
    try {
        const res = await fetch('/api/raw/next');
        const data = await res.json();

        document.getElementById('raw-count-badge').textContent = `Sisa: ${data.remaining}`;
        const imgView = document.getElementById('raw-image-view');
        const emptyView = document.getElementById('raw-empty-view');
        const info = document.getElementById('raw-file-info');

        if (data.file) {
            currentRawFile = data.file;
            imgView.style.display = 'block';
            emptyView.style.display = 'none';
            imgView.src = `/api/image?path=${encodeURIComponent(data.file)}`;
            info.textContent = data.file;
        } else {
            currentRawFile = null;
            imgView.style.display = 'none';
            emptyView.style.display = 'block';
            info.textContent = "";
        }
    } catch (e) {
        console.error("Gagal mengambil gambar mentah:", e);
    }
}

async function moveCurrentFile(endpoint, extra = {}) {
    if (!currentRawFile || movingRawFile) return;
    movingRawFile = true;
    try {
        const res = await fetch(endpoint, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ file: currentRawFile, ...extra })
        });
        const result = await res.json();
        if (result.success) {
            await fetchNextRaw();
            fetchStatus();
        } else {
            alert(result.error);
        }
    } catch (e) {
        console.error(e);
    } finally {
        movingRawFile = false;
    }
}

const labelCurrentFile = clsName => moveCurrentFile('/api/label', { class: clsName });
const skipCurrentFile = () => moveCurrentFile('/api/skip');

async function loadProcessingImages() {
    const revision = ++processingRevision;
    const picker = document.getElementById('processing-image');
    const button = document.getElementById('processing-run');
    const status = document.getElementById('processing-status');
    const previous = picker.value;
    picker.disabled = true;
    button.disabled = true;
    document.getElementById('processing-mode').disabled = false;
    document.getElementById('processing-results').hidden = true;
    setStageBadge('processing-badge', 'idle', 'Belum dipratinjau');
    status.textContent = 'Memuat citra berlabel…';
    try {
        const response = await fetch('/api/processing/images');
        if (!response.ok) throw new Error('Daftar citra gagal dimuat.');
        const {images} = await response.json();
        if (revision !== processingRevision) return;
        picker.replaceChildren(...images.map(path => new Option(path, path)));
        if (images.includes(previous)) picker.value = previous;
        picker.disabled = !images.length;
        button.disabled = !images.length;
        status.textContent = images.length ? '' : 'Belum ada citra berlabel. Tambahkan citra di Dataset.';
    } catch (error) {
        if (revision === processingRevision) {
            setStageBadge('processing-badge', 'failed', 'Gagal');
            status.textContent = error.message;
        }
    }
}

async function previewProcessing() {
    const picker = document.getElementById('processing-image');
    const mode = document.getElementById('processing-mode');
    const button = document.getElementById('processing-run');
    const status = document.getElementById('processing-status');
    const results = document.getElementById('processing-results');
    if (!picker.value || button.disabled) return;
    const revision = ++processingRevision;
    const training = mode.value === 'training';
    const query = new URLSearchParams({image: picker.value, mode: mode.value});
    picker.disabled = mode.disabled = button.disabled = true;
    results.hidden = true;
    setStageBadge('processing-badge', 'running', 'Memproses');
    status.textContent = 'Memproses citra…';

    try {
        const response = await fetch(`/api/processing/preview?${query}`);
        const data = await response.json();
        if (revision !== processingRevision) return;
        if (!response.ok) throw new Error(data.error || 'Pratinjau gagal dimuat.');
        for (const [stage, bytes] of Object.entries(data.images)) {
            document.getElementById(`processing-${stage}`).src = `data:image/jpeg;base64,${bytes}`;
        }
        document.getElementById('processing-variation').hidden = !training;
        document.getElementById('processing-original-size').textContent = data.original_size.join(' × ');
        document.getElementById('processing-resized-size').textContent = data.resized_size.join(' × ');
        const rows = ['Merah', 'Hijau', 'Biru'].map((name, index) => {
            const row = document.createElement('tr');
            const label = document.createElement('th');
            label.scope = 'row';
            label.textContent = name;
            row.append(label);
            for (const values of [data.color_before, data.color_after]) {
                row.insertCell().textContent = values[index].toLocaleString('id-ID', {maximumFractionDigits: 3});
            }
            return row;
        });
        document.getElementById('processing-colors').replaceChildren(...rows);
        results.hidden = false;
        setStageBadge('processing-badge', 'completed', 'Pratinjau siap');
        status.textContent = training
            ? 'Jalankan lagi untuk melihat variasi latihan lainnya.'
            : 'Jalur uji menggunakan ukuran dan skala warna yang sama, tanpa variasi.';
    } catch (error) {
        if (revision === processingRevision) {
            setStageBadge('processing-badge', 'failed', 'Gagal');
            status.textContent = error.message;
        }
    } finally {
        if (revision === processingRevision) picker.disabled = mode.disabled = button.disabled = false;
    }
}

document.getElementById('processing-run').addEventListener('click', previewProcessing);
for (const id of ['processing-image', 'processing-mode']) {
    document.getElementById(id).addEventListener('change', () => {
        document.getElementById('processing-results').hidden = true;
        document.getElementById('processing-status').textContent = '';
        setStageBadge('processing-badge', 'idle', 'Belum dipratinjau');
    });
}

// ----------------------------------------
// TAB 3: TRAINING LIVE
// ----------------------------------------
async function startTraining() {
    const epochs = document.getElementById('train-epochs').value;
    const batch = document.getElementById('train-batch').value;
    const lr = document.getElementById('train-lr').value;
    const arch = document.getElementById('train-model-arch').value;
    const name = document.getElementById('train-model-name').value.trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(name)) {
        alert('Awali nama model dengan huruf atau angka, lalu gunakan huruf, angka, tanda hubung, atau garis bawah.');
        document.getElementById('train-model-name').focus();
        return;
    }

    const btn = document.getElementById('btn-start-train');
    btn.disabled = true;

    try {
        const res = await fetch('/api/train/start', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ epochs, batch_size: batch, lr, model_arch: arch, model_name: name })
        });
        const data = await res.json();
        if (!data.success) {
            document.getElementById('train-epoch-text').textContent = data.error;
            btn.disabled = false;
            return;
        }

        setStageBadge('train-badge', 'running', 'Berjalan');
        // Mulai polling monitor
        if (trainPollInterval) clearInterval(trainPollInterval);
        trainPollInterval = setInterval(pollTrainingStatus, 1000);
        pollTrainingStatus();

    } catch (e) {
        console.error(e);
        btn.disabled = false;
    }
}

function renderTrainingStatus(training) {
    const labels = {idle: 'Menunggu', running: 'Berjalan', completed: 'Selesai', failed: 'Gagal'};
    setStageBadge('train-badge', training.status, labels[training.status]);

    const steps = [...document.querySelectorAll('[data-train-phase]')];
    const currentStep = steps.findIndex(step => step.dataset.trainPhase === training.phase);
    steps.forEach((step, index) => {
        const state = training.status === 'completed' || index < currentStep
            ? 'completed'
            : index === currentStep ? training.status : 'idle';
        step.dataset.state = state;
        const phaseLabel = step.querySelector('.phase-status');
        phaseLabel.textContent = labels[state];
        if (state === 'running') step.setAttribute('aria-current', 'step');
        else step.removeAttribute('aria-current');
    });

    const pct = training.total_epochs ? training.epoch / training.total_epochs * 100 : 0;
    document.getElementById('train-progress-bar').style.width = `${pct}%`;
    document.getElementById('btn-start-train').disabled = training.status === 'running';

    const phaseMessages = {
        split: 'Membagi citra latih, validasi, dan uji…',
        prepare: 'Menyiapkan base model…',
        train: `Epoch selesai: ${training.epoch}/${training.total_epochs}`,
        save: 'Menyimpan model…',
    };
    const messages = {
        idle: 'Menunggu proses…',
        running: phaseMessages[training.phase] || 'Menyiapkan pelatihan…',
        completed: `Model ${training.model} tersimpan dan bisa dipilih di Model aktif.`,
        failed: 'Pelatihan berhenti pada tahap yang ditandai gagal.',
    };
    document.getElementById('train-epoch-text').textContent = messages[training.status];

    const log = [];
    if (training.split_counts) {
        const {train, validation, test, test_source: source} = training.split_counts;
        log.push(`${train} citra latih · ${validation} validasi · ${test} uji dari data/${source}`);
    }
    const percent = value => value.toLocaleString('id-ID', {style: 'percent', maximumFractionDigits: 2});
    for (const item of training.logs) {
        log.push(`Epoch ${item.epoch} · Loss ${item.loss} · Akurasi validasi ${percent(item.validation_accuracy)} · Akurasi seimbang ${percent(item.validation_balanced_accuracy)}`);
    }
    if (training.logs.length) {
        log.push(`Epoch terbaik ${training.logs.at(-1).best_epoch}`);
    }
    if (training.warning) log.push(training.warning);
    if (training.error_message) log.push(training.error_message);
    document.getElementById('train-log-box').textContent = log.join('\n')
        || 'Rincian muncul saat pelatihan berjalan.';
}

async function pollTrainingStatus() {
    try {
        const response = await fetch('/api/status');
        if (!response.ok) throw new Error('Status pelatihan gagal dimuat.');
        const data = await response.json();
        renderTrainingStatus(data.training);
        if (data.training.status !== 'running' && trainPollInterval) {
            clearInterval(trainPollInterval);
            trainPollInterval = null;
            // Pilih model yang baru dilatih agar evaluasi tidak memakai model sebelumnya.
            updateModelPicker(data.models, data.training.status === 'completed' ? data.training.model : undefined);
        }
    } catch (error) {
        document.getElementById('train-epoch-text').textContent = 'Status belum bisa dimuat. Mencoba lagi…';
        console.error(error);
    }
}

// ----------------------------------------
// TAB 4: EVALUASI
// ----------------------------------------
async function runEvaluation(event) {
    const status = document.getElementById('eval-status');
    if (!modelPicker.value) {
        status.textContent = 'Pilih model yang ingin dievaluasi.';
        return;
    }
    const revision = modelRevision;
    const btn = event.currentTarget;
    btn.disabled = true;
    btn.textContent = 'Mengevaluasi…';
    setStageBadge('eval-badge', 'running', 'Berjalan');
    status.textContent = `Menguji model ${modelPicker.value}…`;
    document.getElementById('eval-result-container').style.display = 'none';
    document.getElementById('eval-empty-placeholder').style.display = 'none';

    try {
        const res = await fetch(modelUrl('/api/evaluate'), { method: 'POST' });
        const data = await res.json();
        if (revision !== modelRevision) return;
        if (!res.ok) throw new Error(data.error || 'Evaluasi gagal.');

        document.getElementById('eval-empty-placeholder').style.display = 'none';
        document.getElementById('eval-result-container').style.display = 'block';

        document.getElementById('eval-acc').textContent = `${data.accuracy}%`;
        document.getElementById('eval-total').textContent = `${data.total_samples} citra`;

        // Render tabel confusion matrix
        const tableWrap = document.getElementById('eval-matrix-table');
        let html = '<table class="matrix-table"><thead><tr><th>Label asli / Hasil model</th>';
        data.classes.forEach(c => html += `<th>${escapeHtml(c.replaceAll('_', ' '))}</th>`);
        html += '</tr></thead><tbody>';

        data.confusion_matrix.forEach((row, i) => {
            html += `<tr><th>${escapeHtml(data.classes[i].replaceAll('_', ' '))}</th>`;
            row.forEach((val, j) => {
                const cls = (i === j) ? 'correct' : '';
                html += `<td class="${cls}">${val}</td>`;
            });
            html += '</tr>';
        });
        html += '</tbody></table>';
        tableWrap.innerHTML = html;

        const metricsRows = Object.entries(data.metrics_per_class).map(([name, values]) => {
            const cells = ['precision', 'recall', 'f1'].map(metric =>
                `<td>${(values[metric] * 100).toFixed(2)}%</td>`
            ).join('');
            return `<tr><th>${escapeHtml(name)}</th>${cells}</tr>`;
        }).join('');
        document.getElementById('eval-class-metrics').innerHTML =
            '<table class="matrix-table"><thead><tr><th>Kelas</th><th>Ketepatan prediksi</th><th>Citra yang dikenali</th><th>Skor gabungan</th></tr></thead>' +
            `<tbody>${metricsRows}</tbody></table>`;
        setStageBadge('eval-badge', 'completed', 'Selesai');
        status.textContent = `Model ${modelPicker.value} sudah diuji pada ${data.total_samples} citra.`;
    } catch (error) {
        if (revision === modelRevision) {
            setStageBadge('eval-badge', 'failed', 'Gagal');
            status.textContent = error.message;
        }
    } finally {
        btn.disabled = false;
        btn.textContent = 'Jalankan Evaluasi';
    }
}

// ----------------------------------------
// TAB 5: LIVE TEST & GRAD-CAM
// ----------------------------------------
function clearCameraResult() {
    const overlay = document.getElementById('gradcam-overlay-view');
    overlay.hidden = true;
    overlay.removeAttribute('src');
    document.getElementById('gradcam-empty-view').hidden = false;
    const prediction = document.getElementById('pred-class-text');
    prediction.textContent = '–';
    delete prediction.dataset.prediction;
    document.getElementById('pred-conf-text').textContent = '–';
}

function aspectRatio(width, height) {
    const ratio = width / height;
    return Math.abs(ratio - 4 / 3) <= Math.abs(ratio - 16 / 9) ? '4:3' : '16:9';
}

async function photoFormat(file) {
    const signature = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    if (signature[0] === 0xff && signature[1] === 0xd8) return 'JPEG';
    if (signature[0] === 0x89 && String.fromCharCode(...signature.slice(1, 4)) === 'PNG') return 'PNG';
    if (String.fromCharCode(...signature.slice(8, 12)) === 'WEBP') return 'WebP';
    return '–';
}

async function handleFileSelected(input) {
    const file = input.files[0];
    if (!file) return;

    selectedPhoto = file;
    readyPhoto = null;
    const button = document.getElementById('btn-predict');
    const photo = document.getElementById('camera-original');
    const empty = document.getElementById('camera-original-empty');
    const status = document.getElementById('camera-status');
    const mode = document.getElementById('photo-mode');
    const dimensions = document.getElementById('photo-dimensions');
    const format = document.getElementById('photo-format');
    const ratio = document.getElementById('photo-ratio');
    button.disabled = true;
    button.textContent = 'Deteksi';
    clearCameraResult();
    photo.hidden = true;
    photo.removeAttribute('src');
    empty.hidden = false;
    if (originalPreviewUrl) {
        URL.revokeObjectURL(originalPreviewUrl);
        originalPreviewUrl = null;
    }

    document.getElementById('upload-prompt').textContent = file.name;
    document.getElementById('photo-file-size').textContent =
        `${(file.size / 1024).toLocaleString('id-ID', {maximumFractionDigits: 1})} KB`;
    mode.textContent = dimensions.textContent = format.textContent = ratio.textContent = '–';
    status.textContent = 'Membaca properti foto…';

    try {
        const response = await fetch('/api/photo/properties', {method: 'POST', body: file});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'Properti foto tidak bisa dibaca.');
        const detectedFormat = await photoFormat(file);
        if (selectedPhoto !== file) return;

        format.textContent = detectedFormat;
        ratio.textContent = aspectRatio(data.width, data.height);
        mode.textContent = data.mode;
        dimensions.textContent = `${data.width} × ${data.height} px`;
        originalPreviewUrl = URL.createObjectURL(file);
        photo.src = originalPreviewUrl;
        photo.hidden = false;
        empty.hidden = true;
        readyPhoto = file;
        button.disabled = false;
        status.textContent = '';
    } catch (error) {
        if (selectedPhoto === file) status.textContent = error.message;
    }
}

async function analyzeUploadedImage() {
    const file = readyPhoto;
    if (!file) return;
    const status = document.getElementById('camera-status');
    if (!modelPicker.value) {
        status.textContent = 'Pilih model yang ingin dipakai.';
        return;
    }
    const revision = modelRevision;
    const button = document.getElementById('btn-predict');
    button.disabled = true;
    button.textContent = 'Mendeteksi…';
    status.textContent = '';
    clearCameraResult();

    try {
        const response = await fetch(modelUrl('/api/predict'), {method: 'POST', body: file});
        const data = await response.json();
        if (selectedPhoto !== file || revision !== modelRevision) return;
        if (!response.ok) throw new Error(data.error || 'Deteksi gagal.');

        const prediction = document.getElementById('pred-class-text');
        prediction.textContent = data.prediction.replaceAll('_', ' ');
        prediction.dataset.prediction = data.prediction;
        document.getElementById('pred-conf-text').textContent =
            `${data.confidence.toLocaleString('id-ID', {maximumFractionDigits: 2})}%`;
        const overlay = document.getElementById('gradcam-overlay-view');
        overlay.src = `data:image/jpeg;base64,${data.overlay_base64}`;
        overlay.hidden = false;
        document.getElementById('gradcam-empty-view').hidden = true;
    } catch (error) {
        if (selectedPhoto === file && revision === modelRevision) status.textContent = error.message;
    } finally {
        if (selectedPhoto === file) {
            button.disabled = false;
            button.textContent = 'Deteksi';
        }
    }
}

// Keyboard Shortcut Listener untuk Pelabelan di Tab 1
window.addEventListener('keydown', (e) => {
    // Abaikan pintasan browser (misalnya Cmd+0) dan tombol yang ditahan.
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;

    // Jika sedang di tab dataset
    const activeTab = document.querySelector('.tab-content.active');
    if (activeTab && activeTab.id === 'tab-dataset') {
        if (e.key === '0') skipCurrentFile();
        const keyNum = parseInt(e.key);
        if (!isNaN(keyNum) && keyNum >= 1 && keyNum <= 9) {
            const btns = document.querySelectorAll('#class-buttons-container .btn');
            if (btns[keyNum - 1]) {
                btns[keyNum - 1].click();
            }
        }
    }
});

for (const button of document.querySelectorAll('[data-tab]')) {
    button.addEventListener('click', () => switchTab(button.dataset.tab));
}
// Inisialisasi awal
fetchStatus();
fetchNextRaw();
