let allData = { images: [] };
let filteredIndices = [];
let selectedIndices = new Set();
let lastSelectedIndex = null; // Per lo Shift+Click

// DOM Elements
const fileInput = document.getElementById('file-input');
const docFilter = document.getElementById('doc-filter');
const hideClusteredChk = document.getElementById('hide-clustered-chk');
const clusterFilter = document.getElementById('cluster-filter');
const symbolGrid = document.getElementById('symbol-grid');
const clusterInput = document.getElementById('cluster-id-input');
const applyBtn = document.getElementById('apply-cluster-btn');
const removeBtn = document.getElementById('remove-cluster-btn');
const exportBtn = document.getElementById('export-btn');
// Stats
const selectionCountLabel = document.getElementById('selection-count');
const totalCountLabel = document.getElementById('total-count');
const visibleCountLabel = document.getElementById('visible-count')


// --- Initialization ---
fileInput.addEventListener('change', handleFileLoad);
docFilter.addEventListener('change', renderGrid);
hideClusteredChk.addEventListener('change', renderGrid);
applyBtn.addEventListener('click', applyCluster);
removeBtn.addEventListener('click', removeCluster);
exportBtn.addEventListener('click', exportJSON);
clusterFilter.addEventListener('change', renderGrid);
document.getElementById('select-all-visible').addEventListener('click', selectAllVisible);
document.getElementById('deselect-all').addEventListener('click', () => { selectedIndices.clear(); updateUI(); });

// Shortcut: Enter key to apply cluster
document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && selectedIndices.size > 0 && document.activeElement.tagName !== 'INPUT') {
        applyCluster();
    }
});

function handleFileLoad(e) {
    const file = e.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
        allData = JSON.parse(event.target.result);
        
        // Init cluster_id if missing
        allData.images.forEach(img => {
            if (img.cluster_id === undefined) img.cluster_id = null;
        });

        populateDocFilter();
        populateClusterFilter()
        renderGrid();
        
        docFilter.disabled = false;
        applyBtn.disabled = false;
        removeBtn.disabled = false;
        exportBtn.disabled = false;
        totalCountLabel.innerText = `Total symbols: ${allData.images.length}`;
    };
    reader.readAsText(file);
}

function populateDocFilter() {
    const docs = [...new Set(allData.images.map(img => img.document))];
    docFilter.innerHTML = '<option value="all">All Documents</option>';
    docs.forEach(doc => {
        const opt = document.createElement('option');
        opt.value = doc;
        opt.innerText = doc;
        docFilter.appendChild(opt);
    });
}

function populateClusterFilter() {
    // Recuperiamo tutti i cluster_id unici che non sono null
    const clusters = [...new Set(allData.images
        .map(img => img.cluster_id)
        .filter(id => id !== null))]
        .sort((a, b) => a - b);

    const currentValue = clusterFilter.value;

    clusterFilter.innerHTML = '<option value="all">All Clusters</option><option value="none">Not Clustered</option>';
    
    clusters.forEach(id => {
        const opt = document.createElement('option');
        opt.value = id;
        opt.innerText = `Cluster ${id}`;
        clusterFilter.appendChild(opt);
    });

    clusterFilter.value = currentValue;
}

function renderGrid() {
    const filterValue = docFilter.value;
    const clusterFilterValue = clusterFilter.value;
    const hideClustered = hideClusteredChk.checked;
    
    symbolGrid.innerHTML = '';
    filteredIndices = [];

    allData.images.forEach((img, index) => {
        // Filtering logic:
        const matchesDoc = (filterValue === 'all' || img.document === filterValue);
        const matchesClusteredStatus = !(hideClustered && img.cluster_id !== null);
        let matchesSpecificCluster = true;
        if (clusterFilterValue === 'none') {
            matchesSpecificCluster = (img.cluster_id === null);
        } else if (clusterFilterValue !== 'all') {
            matchesSpecificCluster = (img.cluster_id === parseInt(clusterFilterValue));
        }

        if (matchesDoc && matchesClusteredStatus && matchesSpecificCluster) {
            filteredIndices.push(index);
            
            const card = document.createElement('div');
            card.className = `symbol-card ${selectedIndices.has(index) ? 'selected' : ''}`;
            card.dataset.index = index;

            // Cluster Badge
            const badge = img.cluster_id !== null ? `<span class="cluster-badge">${img.cluster_id}</span>` : '';
            
            card.innerHTML = `
                ${badge}
                <img src="${img.file_path}" loading="lazy" onerror="this.src='https://via.placeholder.com/60?text=Error'">
                <span class="id-label">${img.file_name.split('.')[0]}</span>
            `;

            card.addEventListener('click', (e) => handleSelection(e, index));
            symbolGrid.appendChild(card);
        }
    });
    
    visibleCountLabel.innerText = `Visibles: ${filteredIndices.length}`;
    updateUI();
}

function handleSelection(e, index) {
    if (e.shiftKey && lastSelectedIndex !== null) {
        // Select range
        const start = filteredIndices.indexOf(lastSelectedIndex);
        const end = filteredIndices.indexOf(index);
        const range = filteredIndices.slice(Math.min(start, end), Math.max(start, end) + 1);
        range.forEach(idx => selectedIndices.add(idx));
    } else {
        // Select single (toggle)
        if (selectedIndices.has(index)) {
            selectedIndices.delete(index);
        } else {
            selectedIndices.add(index);
        }
    }
    lastSelectedIndex = index;
    updateUI();
}

function updateUI() {
    // Update graphical classes without re-rendering the entire grid for performance
    document.querySelectorAll('.symbol-card').forEach(card => {
        const idx = parseInt(card.dataset.index);
        card.classList.toggle('selected', selectedIndices.has(idx));
    });
    selectionCountLabel.innerText = `Selected: ${selectedIndices.size}`;
}

function applyCluster() {
    const clusterId = parseInt(clusterInput.value);
    if (isNaN(clusterId)) return alert("Insert a valid integer");

    selectedIndices.forEach(idx => {
        allData.images[idx].cluster_id = clusterId;
    });

    // Suggest the next ID
    clusterInput.value = clusterId + 1;
    
    selectedIndices.clear();
    populateClusterFilter()
    renderGrid(); // Redraw to show updated badges
}

function removeCluster() {
    if (selectedIndices.size === 0) return;
    
    // if (confirm(`Vuoi rimuovere il cluster da queste ${selectedIndices.size} immagini?`)) {
    selectedIndices.forEach(idx => {
        allData.images[idx].cluster_id = null;
    });
    selectedIndices.clear();
    populateClusterFilter()
    renderGrid();
    
}

function selectAllVisible() {
    filteredIndices.forEach(idx => selectedIndices.add(idx));
    updateUI();
}

function exportJSON() {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(allData, null, 4));
    const downloadAnchorNode = document.createElement('a');
    downloadAnchorNode.setAttribute("href", dataStr);
    downloadAnchorNode.setAttribute("download", "symbols_clustered.json");
    document.body.appendChild(downloadAnchorNode);
    downloadAnchorNode.click();
    downloadAnchorNode.remove();
}