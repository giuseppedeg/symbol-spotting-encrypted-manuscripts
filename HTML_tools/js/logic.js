// ─── State ────────────────────────────────────────────────────────────────────

let currentDoc   = null;
let currentAlpha = null;
let data         = null;

// Cache of rendered page nodes keyed by "doc:alpha"
const pageCache = new Map();

// ─── Ground Truth State ───────────────────────────────────────────────────────
// gtIndex: Map<file_path, Set<label>>  built from alphabet_images_labelled.json
// gtRelevant: Map<query_label, number> total relevant symbols in dataset per label
let gtIndex    = null;
let gtRelevant = null;

// Derive "alphabet/symbol_id" label from a full query path
// e.g. "data/.../arabic01/symbol_062_ا.png" → "arabic01/symbol_062_ا"
function queryLabel(qPath) {
    const m = qPath.match(/([^/]+\/[^/]+)$/);
    return m ? m[1].replace(/\.[^.]+$/, '') : qPath;
}

// ─── DOM Helpers ──────────────────────────────────────────────────────────────

const $        = id => document.getElementById(id);
const getScore = ()  => parseFloat($('in').value) || 0;
const getKVals = ()  => $('k-values').value.split(',').map(x => parseInt(x.trim())).filter(x => !isNaN(x));
const pageKey  = (d, a) => `${d}:${a}`;

// ─── File Loading ─────────────────────────────────────────────────────────────

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;
    $('loader-overlay').style.display = 'block';

    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            data = JSON.parse(e.target.result);
            pageCache.clear();
            init();

            let score = 0;
            if (typeof data.last_threshold !== 'undefined') {
                score = data.last_threshold;
            } else {
                const saved = localStorage.getItem('retriever_score');
                if (saved !== null) score = parseFloat(saved);
            }
            sync(score);
        } catch (err) {
            console.error('Error parsing file:', err);
        } finally {
            $('loader-overlay').style.display = 'none';
        }
    };
    reader.readAsText(file);
}

// ─── GT File Loading ──────────────────────────────────────────────────────────

function handleGTFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;
    $('loader-overlay').style.display = 'block';

    const reader = new FileReader();
    reader.onload = e => {
        try {
            const gt = JSON.parse(e.target.result);
            buildGTIndex(gt);
            showGTStatus();
            if (data) applyGTAnnotations();
        } catch (err) {
            console.error('Error parsing GT file:', err);
            alert('Error parsing GT file: ' + err.message);
        } finally {
            $('loader-overlay').style.display = 'none';
        }
    };
    reader.readAsText(file);
}

function buildGTIndex(gt) {
    gtIndex    = new Map();
    gtRelevant = new Map();

    for (const img of (gt.images || [])) {
        const labels = img.labels || [];
        const isNeg  = img.negative || false;
        gtIndex.set(img.file_path, { labels: new Set(labels), negative: isNeg });

        // Count relevant symbols per query label
        for (const lbl of labels) {
            gtRelevant.set(lbl, (gtRelevant.get(lbl) || 0) + 1);
        }
    }
}

function showGTStatus() {
    const el = $('gt-status');
    if (!el) return;
    const total   = gtIndex ? gtIndex.size : 0;
    const labeled = gtIndex ? [...gtIndex.values()].filter(v => v.labels.size > 0).length : 0;
    el.textContent = `GT loaded: ${labeled}/${total} symbols labeled`;
    el.style.color = '#4ade80';
}

function applyGTAnnotations() {
    if (!gtIndex || !data) return;

    let applied = 0;

    Object.keys(data.documents).forEach(doc => {
        Object.keys(data.documents[doc].alphabets).forEach(alpha => {
            const queries = data.documents[doc].alphabets[alpha].queries;
            Object.keys(queries).forEach(qPath => {
                const qlabel = queryLabel(qPath);
                Object.keys(queries[qPath].methods).forEach(method => {
                    queries[qPath].methods[method].forEach(match => {
                        const gt = gtIndex.get(match.path);
                        if (gt) {
                            // TRUE if query label is in symbol's GT labels
                            // FALSE if negative or labeled but doesn't include query label
                            
                            match.false = !(gt.labels.has(qlabel));
                            
                            // Explicitly force false if the GT entry is marked as negative
                            if (gt.negative) match.false = true;
                            
                            applied++;
                        }
                    });
                });
            });
        });
    });

    // Invalidate page cache so GT markers re-render
    pageCache.forEach((page, key) => {
        page.remove();
    });
    pageCache.clear();

    if (data) {
        showPage(currentDoc, currentAlpha);
        calculateMetrics();
    }

    const el = $('gt-status');
    if (el) el.textContent += ` | ${applied} matches annotated`;
}



function init() {
    if (!data) return;

    const docSelect = $('doc-select');
    docSelect.innerHTML = '';
    const docs = Object.keys(data.documents);
    docs.forEach(doc => {
        const opt = document.createElement('option');
        opt.value = opt.textContent = doc;
        docSelect.appendChild(opt);
    });

    if (docs.length > 0) {
        currentDoc = docs[0];
        docSelect.value = currentDoc;
        rebuildAlphaSelect();
    }

    buildSidebar();
    showPage(currentDoc, currentAlpha);
    calculateMetrics();
}

function rebuildAlphaSelect(selectedAlpha = null) {
    const sel = $('alpha-select');
    sel.innerHTML = '';
    const alphas = Object.keys(data.documents[currentDoc].alphabets);
    alphas.forEach(a => {
        const opt = document.createElement('option');
        opt.value = opt.textContent = a;
        sel.appendChild(opt);
    });
    currentAlpha = (selectedAlpha && alphas.includes(selectedAlpha))
        ? selectedAlpha
        : (alphas[0] || null);
    if (currentAlpha) sel.value = currentAlpha;
}

// ─── Navigation ───────────────────────────────────────────────────────────────

function changeDoc() {
    currentDoc = $('doc-select').value;
    rebuildAlphaSelect();
    navigateTo(currentDoc, currentAlpha);
}

function changeAlpha() {
    currentAlpha = $('alpha-select').value;
    navigateTo(currentDoc, currentAlpha);
}

function selectDocAlpha(doc, alpha) {
    currentDoc   = doc;
    currentAlpha = alpha;
    $('doc-select').value   = doc;
    rebuildAlphaSelect(alpha);
    //$('alpha-select').value = alpha;
    navigateTo(doc, alpha);
}

function navigateTo(doc, alpha) {
    updateSidebarActive(doc, alpha);
    showPage(doc, alpha);
    _renderMetrics(doc, alpha);
}

function toggleDocGroup(id) {
    $(id).classList.toggle('collapsed');
}

// ─── Sidebar ──────────────────────────────────────────────────────────────────
// Built once on load. Only active-link classes are swapped on navigation.

function toggleSidebar() {
    const sidebar = $('sidebar');
    const btn     = document.querySelector('.sidebar-toggle');
    const collapsed = sidebar.classList.toggle('collapsed');
    btn.style.left  = collapsed ? '5px' : '292px';
    btn.title       = collapsed ? 'Show sidebar' : 'Hide sidebar';
}

function buildSidebar() {
    const sidebar = $('sidebar-content');
    sidebar.innerHTML = '';

    Object.keys(data.documents).forEach((docName, docIdx) => {
        const isCurrentDoc = docName === currentDoc;
        const group        = document.createElement('div');
        group.className    = `doc-group${isCurrentDoc ? '' : ' collapsed'}`;
        group.id           = `group_${docIdx}`;

        const header       = document.createElement('div');
        header.className   = 'doc-header';
        header.innerHTML   = `<span class="arrow">▼</span><span class="doc-title">${docName}</span>`;
        header.onclick     = () => toggleDocGroup(`group_${docIdx}`);

        const list         = document.createElement('div');
        list.className     = 'alpha-list';

        Object.keys(data.documents[docName].alphabets).forEach(alphaName => {
            const a          = document.createElement('a');
            a.href           = '#';
            a.className      = `nav-link${(isCurrentDoc && alphaName === currentAlpha) ? ' active' : ''}`;
            a.dataset.doc    = docName;
            a.dataset.alpha  = alphaName;
            a.textContent    = alphaName;
            a.onclick        = (e) => { e.preventDefault(); selectDocAlpha(docName, alphaName); };
            list.appendChild(a);
        });

        group.appendChild(header);
        group.appendChild(list);
        sidebar.appendChild(group);
    });
}

function updateSidebarActive(doc, alpha) {
    document.querySelectorAll('#sidebar-content .nav-link').forEach(a => {
        a.classList.toggle('active', a.dataset.doc === doc && a.dataset.alpha === alpha);
    });
    document.querySelectorAll('#sidebar-content .doc-group').forEach(group => {
        const belongs = group.querySelector(`.nav-link[data-doc="${doc}"]`);
        group.classList.toggle('collapsed', !belongs);
    });
}

// ─── Page Cache & Rendering ───────────────────────────────────────────────────
// Each doc/alpha pair is rendered once into a detached <div>, then cached.
// Switching views = hide old div, show (or build-then-show) new div.

let activePage = null;

function showPage(doc, alpha) {
    const content = $('content');
    const key     = pageKey(doc, alpha);

    if (activePage) activePage.style.display = 'none';

    if (!pageCache.has(key)) {
        const page = buildPage(doc, alpha);
        pageCache.set(key, page);
        content.appendChild(page);
    }

    activePage = pageCache.get(key);
    activePage.style.display = '';

    $('page-title').textContent = `${doc} / ${alpha}`;
    applyScoreFilter(activePage);
    applyMethodFilter(activePage);
}

function buildPage(doc, alpha) {
    const wrapper = document.createElement('div');
    const queries = data.documents[doc].alphabets[alpha].queries;
    Object.keys(queries).forEach(queryPath => {
        wrapper.appendChild(buildQueryCard(doc, alpha, queryPath, queries[queryPath]));
    });
    return wrapper;
}

function buildQueryCard(doc, alpha, queryPath, queryData) {
    const card          = document.createElement('div');
    card.className      = 'query-card';

    const thumb         = document.createElement('div');
    thumb.style.cssText = 'text-align:center;min-width:85px;border-right:1px solid #eee;padding-right:15px;';
    const img           = document.createElement('img');
    img.src             = queryPath;
    img.style.width     = '60px';
    const lbl           = document.createElement('div');
    lbl.style.cssText   = 'font-size:0.6em;margin-top:5px;';
    lbl.textContent     = queryPath.split('/').pop();
    thumb.appendChild(img);
    thumb.appendChild(lbl);

    const methodsCol          = document.createElement('div');
    methodsCol.style.flexGrow = '1';
    Object.keys(queryData.methods).forEach(methodName => {
        methodsCol.appendChild(
            buildMethodSection(doc, alpha, queryPath, methodName, queryData.methods[methodName])
        );
    });

    card.appendChild(thumb);
    card.appendChild(methodsCol);
    return card;
}

function buildMethodSection(doc, alpha, queryPath, methodName, matches) {
    const section     = document.createElement('div');
    section.className = `method-section ${methodName.toLowerCase().includes('no') ? 'no-grp' : 'ad-grp'}`;

    const header      = document.createElement('small');
    header.className  = 'header-grp';
    header.textContent = methodName.replace(/_/g, ' ');
    section.appendChild(header);

    const grid        = document.createElement('div');
    grid.className    = 'img-grid';
    matches.forEach((match, idx) => {
        grid.appendChild(buildMatchBox(doc, alpha, queryPath, methodName, match, idx));
    });

    section.appendChild(grid);
    return section;
}

function buildMatchBox(doc, alpha, queryPath, methodName, match, idx) {
    const box           = document.createElement('div');
    box.className       = `match-box${match.false ? ' false' : ''}`;
    box.dataset.score   = match.score;
    // Store lookup coords so onclick needs no closure over mutable vars
    box.dataset.doc     = doc;
    box.dataset.alpha   = alpha;
    box.dataset.query   = queryPath;
    box.dataset.method  = methodName;
    box.dataset.idx     = idx;

    if (match.false) {
        const marker        = document.createElement('div');
        marker.className    = 'false-marker';
        marker.textContent  = 'FALSE';
        box.appendChild(marker);
    }

    // GT badge: show GT label(s) for this symbol if GT is loaded
    if (gtIndex) {
        const gt = gtIndex.get(match.path);
        if (gt) {
            const qlabel    = queryLabel(queryPath);
            const isCorrect = gt.labels.has(qlabel);
            const badge     = document.createElement('div');
            badge.className = 'gt-badge';
            if (gt.negative) {
                badge.textContent = 'GT:NEG';
                badge.style.background = '#6c757d';
            } else if (gt.labels.size === 0) {
                badge.textContent = 'GT:?';
                badge.style.background = '#f5a623';
            } else if (isCorrect) {
                badge.textContent = 'GT:✓';
                badge.style.background = '#28a745';
            } else {
                badge.textContent = 'GT:✗';
                badge.style.background = '#dc3545';
            }
            box.appendChild(badge);
        }
    }

    const img           = document.createElement('img');
    img.loading         = 'lazy';
    img.src             = match.path;
    img.className       = 'match-img';

    const scoreLabel    = document.createElement('small');
    scoreLabel.className = 'score-label';
    scoreLabel.textContent = match.score.toFixed(3);

    box.appendChild(img);
    box.appendChild(document.createElement('br'));
    box.appendChild(scoreLabel);

    // Pass the element directly; no querySelector needed in toggleFalse
    box.onclick = () => toggleFalse(box);
    return box;
}

// ─── Annotation Toggling ──────────────────────────────────────────────────────
// Receives the box element directly — reads coords from its own dataset.

function toggleFalse(box) {
    const { doc, alpha, query, method, idx } = box.dataset;
    const match = data.documents[doc].alphabets[alpha].queries[query].methods[method][parseInt(idx)];
    match.false = !match.false;

    if (match.false) {
        box.classList.add('false');
        const marker        = document.createElement('div');
        marker.className    = 'false-marker';
        marker.textContent  = 'FALSE';
        box.insertBefore(marker, box.firstChild);
    } else {
        box.classList.remove('false');
        box.querySelector('.false-marker')?.remove();
    }

    calculateMetrics();
}

// ─── Bulk Annotation ─────────────────────────────────────────────────────────

function markAllVisibleFalse() {
    if (!activePage) return;

    activePage
        .querySelectorAll('.match-box:not(.s-h):not(.false)')
        .forEach(box => {
            const { doc, alpha, query, method, idx } = box.dataset;
            // Skip boxes hidden by method filter
            if (box.closest('.method-section')?.classList.contains('m-h')) return;

            data.documents[doc].alphabets[alpha].queries[query].methods[method][parseInt(idx)].false = true;

            box.classList.add('false');
            const marker       = document.createElement('div');
            marker.className   = 'false-marker';
            marker.textContent = 'FALSE';
            box.insertBefore(marker, box.firstChild);
        });

    calculateMetrics();
}

function unmarkAllVisibleFalse() {
    if (!activePage) return;

    activePage
        .querySelectorAll('.match-box:not(.s-h).false')
        .forEach(box => {
            if (box.closest('.method-section')?.classList.contains('m-h')) return;

            const { doc, alpha, query, method, idx } = box.dataset;
            data.documents[doc].alphabets[alpha].queries[query].methods[method][parseInt(idx)].false = false;

            box.classList.remove('false');
            box.querySelector('.false-marker')?.remove();
        });

    calculateMetrics();
}

// ─── Score / Filter Controls ──────────────────────────────────────────────────

function sync(value) {
    $('in').value = value;
    $('sl').value = value;
    update(true);
    calculateMetrics();
}

function update(save) {
    const score  = getScore();
    const showAd = $('c-ad').checked;
    const showNo = $('c-no').checked;

    if (save) {
        localStorage.setItem('retriever_score', score);
        localStorage.setItem('retriever_ad',    showAd);
        localStorage.setItem('retriever_no',    showNo);
    }

    // Apply filters to all cached pages so switching is instant
    pageCache.forEach(page => {
        applyScoreFilter(page, score);
        applyMethodFilter(page, showAd, showNo);
    });
}

function applyScoreFilter(page, score = getScore()) {
    page.querySelectorAll('.match-box').forEach(box => {
        box.classList.toggle('s-h', parseFloat(box.dataset.score) < score);
    });
    page.querySelectorAll('.query-card').forEach(card => {
        const hasVisible = card.querySelectorAll('.method-section:not(.m-h) .match-box:not(.s-h)').length > 0;
        card.classList.toggle('hidden', !hasVisible);
    });
}

function applyMethodFilter(page, showAd = $('c-ad').checked, showNo = $('c-no').checked) {
    page.querySelectorAll('.ad-grp').forEach(el => el.classList.toggle('m-h', !showAd));
    page.querySelectorAll('.no-grp').forEach(el => el.classList.toggle('m-h', !showNo));
}

// ─── Metrics ─────────────────────────────────────────────────────────────────

function initMetrics(kValues) {
    const scope = { adaptation: {}, no_adaptation: {} };
    ['adaptation', 'no_adaptation'].forEach(method => {
        kValues.forEach(k => {
            scope[method][`precision@${k}`] = [];
            scope[method][`cover@${k}`]     = [];
            scope[method][`raw_cover@${k}`] = [];
            if (gtIndex) scope[method][`recall@${k}`] = [];
        });
        scope[method].mrr = [];
        if (gtIndex) scope[method].ap = [];   // Average Precision per query → mAP
    });
    return scope;
}

function computeAverages(scope) {
    const result = { adaptation: {}, no_adaptation: {} };
    ['adaptation', 'no_adaptation'].forEach(method => {
        Object.keys(scope[method]).forEach(key => {
            const arr     = scope[method][key];
            const display = key === 'ap' ? 'mAP' : key;
            result[method][display] = arr.length > 0
                ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(3)
                : '0.000';
        });
    });
    return result;
}

function accumulateMetrics(metrics, kValues, threshold) {
    Object.keys(data.documents).forEach(doc => {
        Object.keys(data.documents[doc].alphabets).forEach(alpha => {
            const key     = pageKey(doc, alpha);
            const queries = data.documents[doc].alphabets[alpha].queries;

            Object.keys(queries).forEach(queryPath => {
                const qlabel = queryLabel(queryPath);
                const totalRelevant = gtIndex ? (gtRelevant.get(qlabel) || 0) : 0;

                Object.keys(queries[queryPath].methods).forEach(methodName => {
                    const matches = queries[queryPath].methods[methodName]
                        .filter(m => m.score >= threshold)
                        .sort((a, b) => b.score - a.score);

                    const firstCorrect = matches.findIndex(m => !m.false) + 1;
                    const mrr          = firstCorrect > 0 ? 1 / firstCorrect : 0;
                    const methodKey    = methodName.toLowerCase().includes('no') ? 'no_adaptation' : 'adaptation';
                    const scopes       = [metrics.overall, metrics.documents[doc], metrics.alphabets[key]];

                    scopes.forEach(s => s[methodKey].mrr.push(mrr));

                    // Average Precision (for mAP) — only when GT is loaded
                    if (gtIndex && totalRelevant > 0) {
                        let hits = 0, precSum = 0;
                        matches.forEach((m, i) => {
                            if (!m.false) {
                                hits++;
                                precSum += hits / (i + 1);
                            }
                        });
                        const ap = hits > 0 ? precSum / totalRelevant : 0;
                        scopes.forEach(s => s[methodKey].ap.push(ap));
                    }

                    kValues.forEach(k => {
                        const effectiveK = Math.min(k, matches.length);
                        let precision = 0, cover = 0, rawCover = 0, recall = 0;
                        if (effectiveK > 0) {
                            const topK    = matches.slice(0, effectiveK);
                            const correct = topK.filter(m => !m.false).length;
                            precision     = correct / effectiveK;
                            cover         = correct > 0 ? 1 : 0;
                            rawCover      = 1;
                            // Recall@K needs total relevant from GT
                            if (gtIndex && totalRelevant > 0) {
                                recall = correct / totalRelevant;
                            }
                        }
                        scopes.forEach(s => {
                            s[methodKey][`precision@${k}`].push(precision);
                            s[methodKey][`cover@${k}`].push(cover);
                            s[methodKey][`raw_cover@${k}`].push(rawCover);
                            if (gtIndex) s[methodKey][`recall@${k}`].push(recall);
                        });
                    });
                });
            });
        });
    });
}

function buildMetrics(kValues, threshold) {
    const metrics = { overall: initMetrics(kValues), documents: {}, alphabets: {} };
    Object.keys(data.documents).forEach(doc => {
        metrics.documents[doc] = initMetrics(kValues);
        Object.keys(data.documents[doc].alphabets).forEach(alpha => {
            metrics.alphabets[pageKey(doc, alpha)] = initMetrics(kValues);
        });
    });
    accumulateMetrics(metrics, kValues, threshold);
    return metrics;
}

// Debounce metrics rendering — avoids recalculating on every slider tick
let metricsTimer = null;
function calculateMetrics() {
    clearTimeout(metricsTimer);
    metricsTimer = setTimeout(() => _renderMetrics(), 120);
}

function addSection(title, scope, frag) {
    const avg = computeAverages(scope);
    const h4  = document.createElement('h4');
    h4.textContent = title;
    frag.appendChild(h4);
    ['adaptation', 'no_adaptation'].forEach(method => {
        const h5 = document.createElement('h5');
        h5.textContent = method.replace('_', ' ').toUpperCase();
        frag.appendChild(h5);
        Object.keys(avg[method]).forEach(k => {
            const row = document.createElement('div');
            row.textContent = `${k}: ${avg[method][k]}`;
            frag.appendChild(row);
        });
    });
}

function _renderMetrics() {
    const kValues = getKVals();
    const metrics = buildMetrics(kValues, getScore());
    const display = $('metrics-display');
    const frag    = document.createDocumentFragment();

    addSection('Overall', metrics.overall, frag);

    if (currentDoc && metrics.documents[currentDoc]) {
        addSection(`Document: ${currentDoc}`, metrics.documents[currentDoc], frag);
    }

    if (currentDoc && currentAlpha) {
        const key = pageKey(currentDoc, currentAlpha);
        if (metrics.alphabets[key]) {
            addSection(`Alphabet: ${currentAlpha}`, metrics.alphabets[key], frag);
        }
    }

    display.replaceChildren(frag);
}

function toggleMetrics() {
    $('metrics-panel').classList.toggle('collapsed');
}

// ─── Save / Export ────────────────────────────────────────────────────────────

function saveAnnotations() {
    data.last_threshold = getScore();
    triggerDownload(
        new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
        'results_annotated.json'
    );
}

function downloadCSV() {
    const kValues = getKVals();
    const score   = getScore();
    const metrics = buildMetrics(kValues, score);

    const header = ['document', 'alphabet', 'threshold'];
    ['adaptation', 'no_adaptation'].forEach(method => {
        kValues.forEach(k => {
            header.push(
                `${method}_precision@${k}`,
                `${method}_cover@${k}`,
                `${method}_raw_cover@${k}`
            );
            if (gtIndex) header.push(`${method}_recall@${k}`);
        });
        header.push(`${method}_mrr`);
        if (gtIndex) header.push(`${method}_mAP`);
    });

    function buildRow(doc, alpha, avg) {
        const row = [doc, alpha, score.toFixed(3)];
        ['adaptation', 'no_adaptation'].forEach(method => {
            kValues.forEach(k => {
                row.push(
                    avg[method][`precision@${k}`],
                    avg[method][`cover@${k}`],
                    avg[method][`raw_cover@${k}`]
                );
                if (gtIndex) row.push(avg[method][`recall@${k}`] ?? '');
            });
            row.push(avg[method].mrr);
            if (gtIndex) row.push(avg[method].mAP ?? '');
        });
        return row;
    }

    const rows = [header.join(',')];
    Object.keys(metrics.alphabets).forEach(key => {
        // const [doc, alpha] = key.split(':');
        const splitIdx = key.indexOf(':');
        const doc   = key.slice(0, splitIdx);
        const alpha = key.slice(splitIdx + 1);
        rows.push(buildRow(doc, alpha, computeAverages(metrics.alphabets[key])).join(','));
    });
    rows.push(buildRow('summary', 'all', computeAverages(metrics.overall)).join(','));

    const timestamp = new Date().toISOString().split('T')[0];
    const docSlug   = currentDoc ? currentDoc.replace(/[^a-z0-9]/gi, '_') : 'all';

    triggerDownload(
        new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' }),
        `results_${docSlug}_th${score.toFixed(2)}_${timestamp}.csv`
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

// ─── Boot ─────────────────────────────────────────────────────────────────────

window.onload = () => {
    init();

    document.querySelector('.sidebar-toggle').style.left = '292px';
    
    $('in').value = 0;
    $('sl').value = 0;

    const savedAd = localStorage.getItem('retriever_ad');
    const savedNo = localStorage.getItem('retriever_no');
    if (savedAd !== null) $('c-ad').checked = savedAd === 'true';
    if (savedNo !== null) $('c-no').checked = savedNo === 'true';

    update(false);
};