// VitisGuard Pro Logic

// Section Routing
function showSection(sectionId) {
    document.querySelectorAll('section').forEach(sec => sec.classList.remove('active'));
    document.querySelectorAll('.nav-links a').forEach(link => link.classList.remove('active'));
    
    const targetSection = document.getElementById(sectionId);
    targetSection.classList.add('active');
    
    const navLink = document.getElementById(`nav-${sectionId}`);
    if (navLink) navLink.classList.add('active');

    // Reveal the report link if we are showing a report
    if (sectionId === 'report') {
        document.getElementById('nav-report').style.display = 'inline-block';
    }
}

// File Upload Logic
const fileInput = document.getElementById('file-input');
const uploadStatus = document.getElementById('upload-status');
const loadingArea = document.getElementById('loading-area');
const errorBox = document.getElementById('error-box');

fileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (file) {
        uploadStatus.innerText = `Selected: ${file.name}`;
        await analyzeImage(file);
    }
});

async function analyzeImage(file) {
    // UI Reset
    errorBox.style.display = 'none';
    loadingArea.style.display = 'block';
    
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error("Connection failed");

        const data = await response.json();
        
        if (data.is_training) {
            showError("System Re-calibrating: The AI is currently learning. Please wait.");
        } else if (data.is_denied) {
            showError(data.error_message);
        } else {
            renderReport(data, file);
        }
    } catch (err) {
        showError("The Diagnostic API is offline. Please start 'main.py' and try again.");
    } finally {
        loadingArea.style.display = 'none';
    }
}

function renderReport(data, file) {
    // Image Preview
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('result-img').src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Metadata
    document.getElementById('report-date').innerText = `Draksh Scan ID: ${Math.random().toString(36).substr(2, 9).toUpperCase()} | ${new Date().toLocaleString()}`;
    document.getElementById('final-diagnosis').innerText = data.own.class;

    // Model Performance (Draksh AI)
    document.getElementById('own-class').innerText = data.own.class;
    document.getElementById('own-model-accuracy').innerText = `${(data.own.accuracy * 100).toFixed(1)}%`;
    document.getElementById('own-confidence').innerText = `${(data.own.confidence * 100).toFixed(1)}%`;
    document.getElementById('own-bar').style.width = `${(data.own.confidence * 100)}%`;

    // Model Performance (Baseline)
    document.getElementById('pre-class').innerText = data.pretrained.class;
    document.getElementById('pre-model-accuracy').innerText = `${(data.pretrained.accuracy * 100).toFixed(1)}%`;
    document.getElementById('pre-confidence').innerText = `${(data.pretrained.confidence * 100).toFixed(1)}%`;
    document.getElementById('pre-bar').style.width = `${(data.pretrained.confidence * 100)}%`;

    // Solutions
    if (data.solution) {
        document.getElementById('organic-text').innerHTML = data.solution.organic;
        document.getElementById('chemical-text').innerHTML = data.solution.chemical;
    }

    // Switch View
    showSection('report');
}

function showError(msg) {
    errorBox.innerText = msg;
    errorBox.style.display = 'block';
}

// Initial Animation
window.onload = () => {
    // Check if models are ready
    fetch('http://localhost:8000/')
        .then(res => res.json())
        .then(d => console.log("System Ready"))
        .catch(e => console.log("API Waiting"));
};
