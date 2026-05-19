// ─── State ────────────────────────────────────────────────────────────────────

let rawData   = null;   // parsed clustered JSON  { images: [...] }
let kbData    = null;   // alphabet_images JSON  { font_alphabets, font_images }
                        // also accepts legacy results JSON for backwards compat

// clusters: Map<"collection:doc:clusterId", { collection, doc, clusterId, images: [] }>
let clusters  = new Map();

// gt: Map<clusterKey, { labels: string[], freeLabels: string[], negative: bool }>
let gt        = new Map();

// Navigation state
let currentCollection = null;  // string
let currentDoc        = null;  // string
let filteredClusters  = [];    // ordered list of clusterKeys for current view
let selectedIdx       = null;  // index into filteredClusters

// KB alphabet filter for label panel
let activeKBAlphas = new Set();
let allKBAlphas    = [];

// ─── Helpers ──────────────────────────────────────────────────────────────────

const $ = id => document.getElementById(id);

function clusterKey(collection, doc, clusterId) {
    return `${collection}::${doc}::${clusterId}`;
}

function parseKey(key) {
    const [collection, doc, clusterId] = key.split('::');
    return { collection, doc, clusterId: parseInt(clusterId) };
}

function showLoader(on) {
    $('loader-overlay').style.display = on ? 'flex' : 'none';
}

// ─── File loading ─────────────────────────────────────────────────────────────

function handleFile(event) {
    const file = event.target.files[0];
    if (!file) return;
    showLoader(true);
    const reader = new FileReader();
    reader.onload = e => {
        try {
            rawData = JSON.parse(e.target.result);
            buildClusters();
            buildUI();
        } catch(err) { alert('Error parsing JSON: ' + err.message); }
        finally { showLoader(false); }
    };
    reader.readAsText(file);
}

function handleKBFile(event) {
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
        try {
            kbData = JSON.parse(e.target.result);
            buildKBAlphas();
            if (selectedIdx !== null) refreshLabelPanel();
        } catch(err) { alert('Error parsing KB JSON: ' + err.message); }
    };
    reader.readAsText(file);
}

// Detect which KB format we received
function isAlphabetImagesFormat() {
    return kbData && Array.isArray(kbData.font_images) && Array.isArray(kbData.font_alphabets);
}

// ─── Build cluster index ──────────────────────────────────────────────────────

function buildClusters() {
    clusters.clear();
    gt.clear();

    for (const img of (rawData.images || [])) {
        const key = clusterKey(img.collection, img.document, img.cluster_id);
        if (!clusters.has(key)) {
            clusters.set(key, {
                collection: img.collection,
                doc:        img.document,
                clusterId:  img.cluster_id,
                images:     []
            });
            gt.set(key, { labels: [], freeLabels: [], negative: false });
        }
        clusters.get(key).images.push(img);
    }
}

// ─── KB labels extraction ─────────────────────────────────────────────────────

function buildKBAlphas() {
    let alphaNames;
    if (isAlphabetImagesFormat()) {
        // alphabet_images.json: { font_alphabets: [{id, name}], font_images: [...] }
        alphaNames = kbData.font_alphabets.map(a => a.name);
    } else {
        // legacy results JSON
        const alphaSet = new Set();
        for (const [, doc] of Object.entries(kbData.documents || {})) {
            for (const alpha of Object.keys(doc.alphabets || {})) alphaSet.add(alpha);
        }
        alphaNames = [...alphaSet];
    }
    allKBAlphas    = alphaNames.sort();
    activeKBAlphas = new Set(allKBAlphas);
    buildLabelAlphaFilter();
}

function getKBQueries() {
    // Returns [{alpha, queryPath, label}] for active alphas, deduplicated
    if (!kbData) return [];

    let entries = [];

    if (isAlphabetImagesFormat()) {
        // Build id→name lookup
        const idToName = {};
        for (const a of kbData.font_alphabets) idToName[a.id] = a.name;

        for (const img of kbData.font_images) {
            const alphaName = idToName[img.alphabet_id] || String(img.alphabet_id);
            if (!activeKBAlphas.has(alphaName)) continue;
            entries.push({ alpha: alphaName, queryPath: img.file_path, label: img.label || img.file_name });
        }
    } else {
        // Legacy results JSON
        for (const [, doc] of Object.entries(kbData.documents || {})) {
            for (const [alphaName, alpha] of Object.entries(doc.alphabets || {})) {
                if (!activeKBAlphas.has(alphaName)) continue;
                for (const queryPath of Object.keys(alpha.queries || {})) {
                    entries.push({ alpha: alphaName, queryPath, label: queryPath.split('/').pop() });
                }
            }
        }
        // Deduplicate by queryPath
        const seen = new Set();
        entries = entries.filter(q => { if (seen.has(q.queryPath)) return false; seen.add(q.queryPath); return true; });
    }

    return entries;
}

// ─── Build UI ─────────────────────────────────────────────────────────────────

function buildUI() {
    $('empty-state').classList.add('hidden');
    $('label-panel').classList.remove('hidden');
    $('grid-header').classList.remove('hidden');

    buildNavTree();

    // Show resize handle and restore saved height
    if (window._initResizeHandle) window._initResizeHandle();

    // Select first collection + doc
    const firstKey   = clusters.keys().next().value;
    if (firstKey) {
        const { collection, doc } = parseKey(firstKey);
        setView(collection, doc);
    }

    updateTopbarStats();
    updateProgress();
}

// ─── Sidebar nav tree ─────────────────────────────────────────────────────────

function buildNavTree() {
    const tree = $('nav-tree');
    tree.innerHTML = '';

    // Group by collection → doc
    const colMap = new Map();
    for (const [key, cluster] of clusters) {
        if (!colMap.has(cluster.collection)) colMap.set(cluster.collection, new Map());
        colMap.get(cluster.collection).set(cluster.doc, true);
    }

    let colIdx = 0;
    for (const [col, docs] of colMap) {
        const colDiv = document.createElement('div');
        colDiv.className = 'nav-collection';
        colDiv.id = `nav-col-${colIdx}`;

        const header = document.createElement('div');
        header.className = 'nav-coll-header';
        header.innerHTML = `<span class="nav-arrow">▼</span><span>${col}</span><span class="nav-badge" id="nav-badge-col-${col}">${docs.size}</span>`;
        header.onclick = () => colDiv.classList.toggle('collapsed');

        const docList = document.createElement('div');
        docList.className = 'nav-doc-list';

        for (const [doc] of docs) {
            const link = document.createElement('div');
            link.className = 'nav-doc-link';
            link.dataset.col = col;
            link.dataset.doc = doc;

            const nameSpan = document.createElement('span');
            nameSpan.textContent = doc;
            nameSpan.style.flex = '1';
            link.appendChild(nameSpan);

            // Copy button
            const btnCopy = document.createElement('button');
            btnCopy.className   = 'nav-doc-action';
            btnCopy.textContent = '⎘';
            btnCopy.title       = 'Copy labels from this document';
            btnCopy.onclick = e => { e.stopPropagation(); copyDocLabels(col, doc, btnCopy); };
            link.appendChild(btnCopy);

            // Paste button
            const btnPaste = document.createElement('button');
            btnPaste.className   = 'nav-doc-action paste';
            btnPaste.textContent = '⎙';
            btnPaste.title       = 'Paste labels into this document';
            btnPaste.onclick = e => { e.stopPropagation(); pasteDocLabels(col, doc, btnPaste); };
            link.appendChild(btnPaste);

            const badge = document.createElement('span');
            badge.className = 'nav-doc-badge';
            badge.id        = `nav-badge-doc-${col}-${doc}`;
            badge.textContent = '–';
            link.appendChild(badge);

            link.onclick = () => setView(col, doc);
            docList.appendChild(link);
        }

        colDiv.appendChild(header);
        colDiv.appendChild(docList);
        tree.appendChild(colDiv);
        colIdx++;
    }

    updateNavBadges();
}

function updateNavBadges() {
    // Per-doc progress badges
    const docDone  = new Map();
    const docTotal = new Map();

    for (const [key, cluster] of clusters) {
        const k = `${cluster.collection}::${cluster.doc}`;
        docTotal.set(k, (docTotal.get(k) || 0) + 1);
        const g = gt.get(key);
        if (g.negative || g.labels.length > 0 || g.freeLabels.length > 0) {
            docDone.set(k, (docDone.get(k) || 0) + 1);
        }
    }

    for (const [k, total] of docTotal) {
        const [col, doc] = k.split('::');
        const done  = docDone.get(k) || 0;
        const el    = $(`nav-badge-doc-${col}-${doc}`);
        if (el) el.textContent = `${done}/${total}`;
    }
}

function updateNavActive() {
    document.querySelectorAll('.nav-doc-link').forEach(el => {
        el.classList.toggle('active', el.dataset.col === currentCollection && el.dataset.doc === currentDoc);
    });
}

// ─── Copy / Paste doc labels ──────────────────────────────────────────────────

// clipboard: array of { clusterId, labels, freeLabels, negative }
// sorted by clusterId so paste can match by position or by id
let labelClipboard = null;   // { sourceCol, sourceDoc, entries: [...] }

function copyDocLabels(col, doc, btn) {
    const entries = [];
    for (const [key, cluster] of clusters) {
        if (cluster.collection !== col || cluster.doc !== doc) continue;
        const g = gt.get(key);
        entries.push({
            clusterId:  cluster.clusterId,
            labels:     [...g.labels],
            freeLabels: [...g.freeLabels],
            negative:   g.negative,
        });
    }
    entries.sort((a, b) => a.clusterId - b.clusterId);
    labelClipboard = { sourceCol: col, sourceDoc: doc, entries };

    // Visual feedback
    flashBtn(btn, '✓', '#4ade80');

    // Highlight all paste buttons so the user knows where to paste
    document.querySelectorAll('.nav-doc-action.paste').forEach(b => b.classList.add('ready'));
}

function pasteDocLabels(col, doc, btn) {
    if (!labelClipboard) { flashBtn(btn, '!', '#e05c6a'); return; }

    const srcEntries = labelClipboard.entries;
    // Get destination clusters sorted by id
    const destKeys = [];
    for (const [key, cluster] of clusters) {
        if (cluster.collection !== col || cluster.doc !== doc) continue;
        destKeys.push(key);
    }
    destKeys.sort((a, b) => clusters.get(a).clusterId - clusters.get(b).clusterId);

    if (destKeys.length === 0) return;

    // Strategy: match by clusterId if found, otherwise match by position
    const srcById = new Map(srcEntries.map(e => [e.clusterId, e]));

    for (let i = 0; i < destKeys.length; i++) {
        const key     = destKeys[i];
        const cluster = clusters.get(key);
        const src     = srcById.has(cluster.clusterId)
            ? srcById.get(cluster.clusterId)   // same cluster id → exact match
            : srcEntries[i] ?? null;            // fallback: positional

        if (!src) continue;
        const g = gt.get(key);
        g.labels     = [...src.labels];
        g.freeLabels = [...src.freeLabels];
        g.negative   = src.negative;
    }

    // Refresh UI
    renderGrid();
    updateProgress();
    updateNavBadges();
    if (selectedIdx !== null && currentCollection === col && currentDoc === doc) {
        selectCluster(selectedIdx);
    }

    flashBtn(btn, '✓', '#4ade80');
    document.querySelectorAll('.nav-doc-action.paste').forEach(b => b.classList.remove('ready'));
}

function flashBtn(btn, symbol, color) {
    const orig = btn.textContent;
    const origColor = btn.style.color;
    btn.textContent = symbol;
    btn.style.color = color;
    setTimeout(() => { btn.textContent = orig; btn.style.color = origColor; }, 900);
}



function setView(collection, doc) {
    currentCollection = collection;
    currentDoc        = doc;
    updateNavActive();
    renderGrid();
    if (filteredClusters.length > 0) {
        selectCluster(0);
    }
}

// ─── Grid rendering ───────────────────────────────────────────────────────────

function renderGrid() {
    if (!currentCollection || !currentDoc) return;

    const showLabeled   = $('show-labeled').checked;
    const showUnlabeled = $('show-unlabeled').checked;
    const showNeg       = $('show-negative').checked;
    const search        = ($('search-input').value || '').toLowerCase();
    const sort          = $('sort-select').value;

    // Collect keys for current doc
    let keys = [];
    for (const [key, cluster] of clusters) {
        if (cluster.collection !== currentCollection || cluster.doc !== currentDoc) continue;
        const g = gt.get(key);
        const isNeg  = g.negative;
        const isLab  = !isNeg && (g.labels.length > 0 || g.freeLabels.length > 0);
        const isUnlab = !isNeg && !isLab;
        if (isNeg   && !showNeg)       continue;
        if (isLab   && !showLabeled)   continue;
        if (isUnlab && !showUnlabeled) continue;
        if (search && !String(cluster.clusterId).includes(search)) continue;
        keys.push(key);
    }

    // Sort
    keys.sort((a, b) => {
        const ca = clusters.get(a), cb = clusters.get(b);
        const ga = gt.get(a), gb = gt.get(b);
        if (sort === 'id-asc')    return ca.clusterId - cb.clusterId;
        if (sort === 'size-desc') return cb.images.length - ca.images.length;
        if (sort === 'unlabeled') {
            const au = !ga.negative && ga.labels.length === 0 && ga.freeLabels.length === 0;
            const bu = !gb.negative && gb.labels.length === 0 && gb.freeLabels.length === 0;
            return (bu ? 1 : 0) - (au ? 1 : 0);
        }
        return 0;
    });

    filteredClusters = keys;

    const grid = $('symbol-grid');
    grid.innerHTML = '';
    for (let i = 0; i < keys.length; i++) {
        grid.appendChild(buildClusterCard(keys[i], i));
    }

    $('grid-title').textContent = `${currentCollection} / ${currentDoc} — ${keys.length} clusters`;

    // Restore selection if possible
    if (selectedIdx !== null && selectedIdx < filteredClusters.length) {
        highlightCard(selectedIdx);
    }
}

function buildClusterCard(key, idx) {
    const cluster = clusters.get(key);
    const g       = gt.get(key);
    const isNeg   = g.negative;
    const isLab   = !isNeg && (g.labels.length > 0 || g.freeLabels.length > 0);

    const card = document.createElement('div');
    card.className = `sym-card${isLab ? ' labeled' : ''}${isNeg ? ' negative' : ''}${selectedIdx === idx ? ' selected' : ''}`;
    card.dataset.idx = idx;
    card.onclick = () => selectCluster(idx);

    const dot = document.createElement('div');
    dot.className = 'sym-status';
    card.appendChild(dot);

    // Mosaic: up to 4 sample images
    const samples = cluster.images.slice(0, 4);
    const mosaic  = document.createElement('div');
    mosaic.className = `card-mosaic${samples.length === 1 ? ' single' : ''}`;
    for (const img of samples) {
        const i   = document.createElement('img');
        i.src     = img.file_path;
        i.loading = 'lazy';
        i.alt     = img.file_name;
        mosaic.appendChild(i);
    }
    card.appendChild(mosaic);

    const idDiv = document.createElement('div');
    idDiv.className   = 'sym-id';
    idDiv.textContent = `C${cluster.clusterId}`;
    card.appendChild(idDiv);

    const sizeDiv = document.createElement('div');
    sizeDiv.className   = 'sym-size';
    sizeDiv.textContent = `${cluster.images.length} symbols`;
    card.appendChild(sizeDiv);

    // Label badges
    const labDiv = document.createElement('div');
    labDiv.className = 'sym-labels';
    const allLabels = [...g.labels.map(l => ({ text: l.split('/').pop(), cls: '' })),
                       ...g.freeLabels.map(l => ({ text: l, cls: 'free' }))];
    for (const { text, cls } of allLabels.slice(0, 3)) {
        const b = document.createElement('div');
        b.className   = `sym-label-badge ${cls}`;
        b.textContent = text;
        labDiv.appendChild(b);
    }
    if (allLabels.length > 3) {
        const b = document.createElement('div');
        b.className   = 'sym-label-badge';
        b.textContent = `+${allLabels.length - 3}`;
        labDiv.appendChild(b);
    }
    if (isNeg) {
        const b = document.createElement('div');
        b.className   = 'sym-label-badge neg';
        b.textContent = '✕ neg';
        labDiv.appendChild(b);
    }
    card.appendChild(labDiv);

    return card;
}

function highlightCard(idx) {
    document.querySelectorAll('.sym-card').forEach(c => c.classList.remove('selected'));
    const cards = document.querySelectorAll('.sym-card');
    if (cards[idx]) {
        cards[idx].classList.add('selected');
        cards[idx].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
}

// ─── Cluster selection / label panel ─────────────────────────────────────────

function selectCluster(idx) {
    selectedIdx = idx;
    const key = filteredClusters[idx];
    if (!key) return;
    const cluster = clusters.get(key);
    const g       = gt.get(key);

    // Meta
    $('cluster-title').textContent = `Cluster ${cluster.clusterId}`;
    $('cluster-sub').textContent   = `${cluster.collection} / ${cluster.doc} · ${cluster.images.length} symbols`;
    $('cluster-size-lbl').textContent = cluster.images.length;

    // Symbol strip (all images)
    const strip = $('sym-strip');
    strip.innerHTML = '';
    for (const img of cluster.images) {
        const el   = document.createElement('img');
        el.src     = img.file_path;
        el.loading = 'lazy';
        el.alt     = img.file_name;
        el.title   = img.file_name;
        strip.appendChild(el);
    }

    refreshLabelPanel();
    highlightCard(idx);
}

function refreshLabelPanel() {
    if (selectedIdx === null) return;
    const key = filteredClusters[selectedIdx];
    if (!key) return;
    const g = gt.get(key);

    // KB chips
    const area = $('query-chips-area');
    area.innerHTML = '';

    const queries = getKBQueries();
    if (queries.length === 0 && g.freeLabels.length === 0) {
        const empty = document.createElement('div');
        empty.className   = 'empty-chips';
        empty.textContent = 'Load a results JSON to populate KB label chips, or use free-text labels below.';
        area.appendChild(empty);
    }

    for (const q of queries) {
        const chip = document.createElement('div');
        chip.className   = `query-chip${g.labels.includes(q.queryPath) ? ' selected' : ''}`;
        chip.dataset.qpath = q.queryPath;

        const img = document.createElement('img');
        img.src = q.queryPath;
        img.alt = q.label;

        const lbl = document.createElement('span');
        lbl.textContent = q.label;

        chip.appendChild(img);
        chip.appendChild(lbl);
        chip.onclick = () => toggleLabel(key, q.queryPath, chip);
        area.appendChild(chip);
    }

    // Free-label chips
    for (const fl of g.freeLabels) {
        area.appendChild(buildFreeChip(key, fl));
    }

    // Negative button
    $('btn-negative').classList.toggle('active', g.negative);
    $('btn-negative').textContent = g.negative ? '✕ Marked as negative' : '✕ Mark as negative';

    updateLabelCount(key);
}

function buildFreeChip(key, label) {
    const chip = document.createElement('div');
    chip.className = 'free-chip';
    chip.textContent = label;
    const rm = document.createElement('span');
    rm.className   = 'remove-chip';
    rm.textContent = '×';
    rm.onclick = () => removeFreeLabel(key, label);
    chip.appendChild(rm);
    return chip;
}

// ─── Label toggling ───────────────────────────────────────────────────────────

function toggleLabel(key, queryPath, chip) {
    const g = gt.get(key);
    g.negative = false;

    const i = g.labels.indexOf(queryPath);
    if (i >= 0) { g.labels.splice(i, 1); chip.classList.remove('selected'); }
    else         { g.labels.push(queryPath); chip.classList.add('selected'); }

    $('btn-negative').classList.remove('active');
    $('btn-negative').textContent = '✕ Mark as negative';

    updateLabelCount(key);
    refreshCard(key);
    updateProgress();
    updateNavBadges();
}

function toggleNegative() {
    if (selectedIdx === null) return;
    const key = filteredClusters[selectedIdx];
    const g   = gt.get(key);
    g.negative = !g.negative;
    if (g.negative) {
        g.labels     = [];
        g.freeLabels = [];
        // deselect chips
        document.querySelectorAll('#query-chips-area .query-chip.selected').forEach(c => c.classList.remove('selected'));
        document.querySelectorAll('#query-chips-area .free-chip').forEach(c => c.remove());
    }
    $('btn-negative').classList.toggle('active', g.negative);
    $('btn-negative').textContent = g.negative ? '✕ Marked as negative' : '✕ Mark as negative';
    updateLabelCount(key);
    refreshCard(key);
    updateProgress();
    updateNavBadges();
}

function clearLabels() {
    if (selectedIdx === null) return;
    const key = filteredClusters[selectedIdx];
    const g   = gt.get(key);
    g.labels     = [];
    g.freeLabels = [];
    g.negative   = false;
    refreshLabelPanel();
    refreshCard(key);
    updateProgress();
    updateNavBadges();
}

function updateLabelCount(key) {
    const g = gt.get(key);
    const n = g.labels.length + g.freeLabels.length;
    $('label-count').textContent = g.negative ? 'negative' : `${n} label${n !== 1 ? 's' : ''}`;
}

// ─── Free labels ──────────────────────────────────────────────────────────────

function handleFreeLabelKey(e) {
    if (e.key === 'Enter') addFreeLabel();
}

function addFreeLabel() {
    if (selectedIdx === null) return;
    const input = $('free-label-input');
    const val   = input.value.trim();
    if (!val) return;
    const key = filteredClusters[selectedIdx];
    const g   = gt.get(key);
    if (!g.freeLabels.includes(val)) {
        g.freeLabels.push(val);
        g.negative = false;
        $('query-chips-area').appendChild(buildFreeChip(key, val));
        updateLabelCount(key);
        refreshCard(key);
        updateProgress();
        updateNavBadges();
    }
    input.value = '';
}

function removeFreeLabel(key, label) {
    const g = gt.get(key);
    const i = g.freeLabels.indexOf(label);
    if (i >= 0) g.freeLabels.splice(i, 1);
    refreshLabelPanel();
    refreshCard(key);
    updateProgress();
    updateNavBadges();
}

// ─── KB alpha filter ──────────────────────────────────────────────────────────

function buildLabelAlphaFilter() {
    const wrap = $('label-alpha-filter');
    wrap.innerHTML = '';
    for (const alpha of allKBAlphas) {
        const chip = document.createElement('div');
        chip.className   = 'alpha-chip active';
        chip.textContent = alpha;
        chip.dataset.alpha = alpha;
        chip.onclick = () => {
            if (activeKBAlphas.has(alpha)) { activeKBAlphas.delete(alpha); chip.classList.remove('active'); }
            else                           { activeKBAlphas.add(alpha);    chip.classList.add('active'); }
            if (selectedIdx !== null) refreshLabelPanel();
        };
        wrap.appendChild(chip);
    }
}

// ─── Card refresh ─────────────────────────────────────────────────────────────

function refreshCard(key) {
    const idx = filteredClusters.indexOf(key);
    if (idx < 0) return;
    const cards = document.querySelectorAll('.sym-card');
    if (!cards[idx]) return;
    const newCard = buildClusterCard(key, idx);
    cards[idx].replaceWith(newCard);
}

// ─── Navigation ───────────────────────────────────────────────────────────────

function navCluster(dir) {
    if (!filteredClusters.length) return;
    const next = Math.max(0, Math.min(filteredClusters.length - 1, (selectedIdx ?? 0) + dir));
    selectCluster(next);
}

// ─── Progress ─────────────────────────────────────────────────────────────────

function updateProgress() {
    let total = 0, done = 0;
    for (const [, g] of gt) {
        total++;
        if (g.negative || g.labels.length > 0 || g.freeLabels.length > 0) done++;
    }
    const pct = total > 0 ? (done / total * 100) : 0;
    $('progress-fill').style.width = pct + '%';
    $('progress-text').textContent = `${done} / ${total} clusters (${pct.toFixed(1)}%)`;
    updateTopbarStats();
}

function updateTopbarStats() {
    let total = 0, labeled = 0, negative = 0;
    for (const [, g] of gt) {
        total++;
        if (g.negative) negative++;
        else if (g.labels.length > 0 || g.freeLabels.length > 0) labeled++;
    }
    const unlabeled = total - labeled - negative;
    $('topbar-stats').innerHTML = `
        <div class="stat-pill"><strong>${total}</strong> clusters</div>
        <div class="stat-pill"><strong style="color:var(--accent2)">${labeled}</strong> labeled</div>
        <div class="stat-pill"><strong style="color:var(--danger)">${negative}</strong> negative</div>
        <div class="stat-pill"><strong style="color:var(--text3)">${unlabeled}</strong> unlabeled</div>
    `;
}

// ─── Save / Export ────────────────────────────────────────────────────────────

// "data/symbols/from_font/Symbols_images/arabic02/ٯ.png" → "arabic02/ٯ.png"
// Free-text labels and already-short labels are returned unchanged.
function shortenLabel(l) {
    // Match the last two path segments: <alphabet>/<file>
    const m = l.match(/([^/]+\/[^/]+)$/);
    return m ? m[1].replace(/\.[^.]+$/, '') : l;
}

function saveGT() {
    // Build output: annotate original images array
    const annotatedImages = (rawData.images || []).map(img => {
        const key = clusterKey(img.collection, img.document, img.cluster_id);
        const g   = gt.get(key) || { labels: [], freeLabels: [], negative: false };
        return {
            ...img,
            labels:     [...g.labels.map(shortenLabel), ...g.freeLabels],
            negative:   g.negative,
            cluster_labeled: g.labels.length > 0 || g.freeLabels.length > 0 || g.negative
        };
    });

    // Also build cluster-level summary
    const clusterSummary = {};
    for (const [key, cluster] of clusters) {
        const g = gt.get(key);
        clusterSummary[key] = {
            collection:  cluster.collection,
            document:    cluster.doc,
            cluster_id:  cluster.clusterId,
            size:        cluster.images.length,
            labels:      [...g.labels.map(shortenLabel), ...g.freeLabels],
            negative:    g.negative,
        };
    }

    const output = {
        version:          2,
        created:          new Date().toISOString(),
        total_clusters:   clusters.size,
        total_images:     annotatedImages.length,
        labeled_clusters: [...gt.values()].filter(g => g.labels.length > 0 || g.freeLabels.length > 0).length,
        negative_clusters: [...gt.values()].filter(g => g.negative).length,
        cluster_summary:  clusterSummary,
        images:           annotatedImages,
    };

    triggerDownload(
        new Blob([JSON.stringify(output, null, 2)], { type: 'application/json' }),
        `ground_truth_clusters_${new Date().toISOString().split('T')[0]}.json`
    );
}

function importGT(event) {
    const file = event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
        try {
            const imported = JSON.parse(e.target.result);
            let count = 0;
            const src = imported.cluster_summary || imported;
            
            // Get all paths from the imported GT to match against currently loaded KB queries
            const availableKBPaths = getKBQueries().map(q => q.queryPath);

            for (const [key, entry] of Object.entries(src)) {
                if (gt.has(key)) {
                    const savedLabels = entry.labels || [];
                    const clusterGT = gt.get(key);
                    
                    clusterGT.labels = [];
                    clusterGT.freeLabels = [];
                    clusterGT.negative = entry.negative || false;

                    savedLabels.forEach(savedLabel => {
                        // check if saved label (shortened) corresponds to any loaded chip (long path)
                        const matchingPath = availableKBPaths.find(path => path.includes(savedLabel));
                        
                        if (matchingPath) {
                            clusterGT.labels.push(matchingPath);
                        } else if (!savedLabel.includes('/')) {
                            clusterGT.freeLabels.push(savedLabel);
                        } else {
                            // if has a slash but we do not find the chip, we put it in freeLabels to not lose it
                            clusterGT.freeLabels.push(savedLabel);
                        }
                    });
                    count++;
                }
            }
            
            // Refresh
            renderGrid();
            updateProgress();
            updateNavBadges();
            if (selectedIdx !== null) selectCluster(selectedIdx);
            
            alert(`GT importata: ${count} cluster aggiornati.`);
        } catch(err) { 
            console.error(err);
            alert('Errore durante l\'importazione: ' + err.message); 
        }
    };
    reader.readAsText(file);
    event.target.value = '';
}

function exportCSV() {
    const rows = ['collection,document,cluster_id,size,negative,labels'];
    for (const [key, cluster] of clusters) {
        const g    = gt.get(key);
        const lbls = [...g.labels.map(shortenLabel), ...g.freeLabels].join('|');
        rows.push([
            `"${cluster.collection}"`,
            `"${cluster.doc}"`,
            cluster.clusterId,
            cluster.images.length,
            g.negative,
            `"${lbls}"`
        ].join(','));
    }
    triggerDownload(
        new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' }),
        `gt_clusters_${new Date().toISOString().split('T')[0]}.csv`
    );
}

function triggerDownload(blob, filename) {
    const url  = URL.createObjectURL(blob);
    const link = Object.assign(document.createElement('a'), { href: url, download: filename });
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
}

// ─── Sidebar toggle ───────────────────────────────────────────────────────────

function toggleSidebar() {
    const sb  = $('sidebar');
    const btn = $('sidebar-toggle');
    const collapsed = sb.classList.toggle('collapsed');
    btn.classList.toggle('shifted', collapsed);
}

// ─── Chip zoom ────────────────────────────────────────────────────────────────

const CHIP_ZOOM_KEY     = 'gt_chip_zoom';
const CHIP_ZOOM_DEFAULT = 18;

function setChipZoom(val) {
    const px = parseInt(val);
    document.documentElement.style.setProperty('--chip-img-size', px + 'px');
    const slider = $('chips-zoom');
    if (slider) slider.value = px;
    localStorage.setItem(CHIP_ZOOM_KEY, px);
}

function resetChipZoom() {
    setChipZoom(CHIP_ZOOM_DEFAULT);
}

// Restore on load
(function() {
    const saved = localStorage.getItem(CHIP_ZOOM_KEY);
    if (saved) setChipZoom(parseInt(saved));
})();

// Mouse-wheel zoom on the chips area
document.addEventListener('wheel', e => {
    const area = $('query-chips-area');
    if (!area || !area.contains(e.target)) return;
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const current = parseInt(getComputedStyle(document.documentElement).getPropertyValue('--chip-img-size')) || CHIP_ZOOM_DEFAULT;
    const delta   = e.deltaY < 0 ? 4 : -4;
    const next    = Math.max(14, Math.min(96, current + delta));
    setChipZoom(next);
}, { passive: false });

// ─── Keyboard shortcuts ───────────────────────────────────────────────────────

document.addEventListener('keydown', e => {
    if (!rawData) return;
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    if (e.key === 'ArrowRight') { e.preventDefault(); navCluster(+1); }
    if (e.key === 'ArrowLeft')  { e.preventDefault(); navCluster(-1); }
    if (e.key === 'n' || e.key === 'N') toggleNegative();
    if (e.key === 'u' || e.key === 'U') clearLabels();
});

// ─── Panel resize ─────────────────────────────────────────────────────────────

(function initResize() {
    const STORAGE_KEY = 'gt_panel_height';
    const MIN_H = 120;   // px — panel can't go below this
    const MAX_H = 600;   // px — panel can't exceed this

    let dragging  = false;
    let startY    = 0;
    let startH    = 0;

    function showHandle() {
        $('resize-handle').classList.remove('hidden');
    }

    // Called from buildUI() after data loads
    window._initResizeHandle = function() {
        showHandle();
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved) applyHeight(parseInt(saved));
    };

    function applyHeight(h) {
        h = Math.max(MIN_H, Math.min(MAX_H, h));
        $('label-panel').style.height = h + 'px';
        localStorage.setItem(STORAGE_KEY, h);
    }

    document.addEventListener('mousedown', e => {
        const handle = $('resize-handle');
        if (!handle || !e.target.closest('#resize-handle')) return;
        dragging = true;
        startY   = e.clientY;
        startH   = $('label-panel').getBoundingClientRect().height;
        handle.classList.add('dragging');
        document.body.style.cursor    = 'ns-resize';
        document.body.style.userSelect = 'none';
        e.preventDefault();
    });

    document.addEventListener('mousemove', e => {
        if (!dragging) return;
        const delta = e.clientY - startY;
        applyHeight(startH + delta);
    });

    document.addEventListener('mouseup', () => {
        if (!dragging) return;
        dragging = false;
        $('resize-handle').classList.remove('dragging');
        document.body.style.cursor     = '';
        document.body.style.userSelect = '';
    });

    // Touch support
    document.addEventListener('touchstart', e => {
        const handle = $('resize-handle');
        if (!handle || !e.target.closest('#resize-handle')) return;
        dragging = true;
        startY   = e.touches[0].clientY;
        startH   = $('label-panel').getBoundingClientRect().height;
        handle.classList.add('dragging');
        e.preventDefault();
    }, { passive: false });

    document.addEventListener('touchmove', e => {
        if (!dragging) return;
        applyHeight(startH + (e.touches[0].clientY - startY));
        e.preventDefault();
    }, { passive: false });

    document.addEventListener('touchend', () => {
        dragging = false;
        $('resize-handle')?.classList.remove('dragging');
    });
})();