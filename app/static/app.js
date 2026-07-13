document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const fileInfo = document.getElementById('file-info');
    const filenameDisplay = document.getElementById('filename-display');
    const submitBtn = document.getElementById('submitBtn');
    const newBtn = document.getElementById('newBtn');
    const summaryBtn = document.getElementById('summaryBtn');
    const summaryPanel = document.getElementById('summaryPanel');
    const summaryContent = document.getElementById('summaryContent');

    const uploadSection = document.getElementById('upload-section');
    const processingSection = document.getElementById('processing-section');
    const resultSection = document.getElementById('result-section');
    const processingStatus = document.getElementById('processing-status');

    let selectedFile = null;
    let pollInterval = null;
    let currentTranscriptText = '';  // Store transcript text for summary

    // --- Drag & Drop logic ---
    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFileSelect(e.target.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('audio/')) {
            alert('Please select a valid audio file (e.g. mp3, wav, m4a)');
            return;
        }
        selectedFile = file;
        dropzone.style.display = 'none';
        fileInfo.classList.remove('hidden');
        filenameDisplay.textContent = `Selected: ${file.name}`;
    }

    // --- Upload and Poll logic ---
    submitBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        switchSection(uploadSection, processingSection);
        
        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/transcribe', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();
            
            if (data.job_id) {
                startPolling(data.job_id);
            } else {
                throw new Error("Failed to start job");
            }
        } catch (error) {
            alert('Upload failed: ' + error.message);
            switchSection(processingSection, uploadSection);
        }
    });

    function startPolling(jobId) {
        let startTime = Date.now();
        
        pollInterval = setInterval(async () => {
            // Update live timer
            const elapsedSeconds = Math.floor((Date.now() - startTime) / 1000);
            document.getElementById('processing-time').textContent = `Elapsed Time: ${formatTime(elapsedSeconds)}`;

            try {
                const res = await fetch(`/jobs/${jobId}`);
                const data = await res.json();

                if (data.status) {
                    processingStatus.textContent = data.status.toUpperCase();
                }

                if (data.status === 'done') {
                    clearInterval(pollInterval);
                    showResults(data.result);
                } else if (data.status === 'error') {
                    clearInterval(pollInterval);
                    alert('Transcription Error: ' + data.error);
                    switchSection(processingSection, uploadSection);
                }
            } catch (err) {
                console.error("Polling error:", err);
            }
        }, 3000);
    }

    // --- Result rendering ---
    function showResults(result) {
        switchSection(processingSection, resultSection);

        // Render Stats
        document.getElementById('transcript-stats').innerHTML = `
            <div class="stat-box">
                <span>Time Taken</span>
                <strong>${result.processing_time}</strong>
            </div>
            <div class="stat-box">
                <span>Speakers Found</span>
                <strong>${result.speakers_detected}</strong>
            </div>
        `;

        // Render Transcript
        const container = document.getElementById('transcript-container');
        container.innerHTML = ''; // clear

        // The text is returned as lines like "[SPEAKER_00 1.2s] Hello world"
        const lines = result.text.split('\n');
        
        // Build a color map for speakers
        const speakerColors = ['speaker-1', 'speaker-2', 'speaker-3', 'speaker-4'];
        const speakerMap = {};
        let colorIdx = 0;

        lines.forEach(line => {
            // Regex to parse [SPEAKER_00 1.2s] Text
            const match = line.match(/^\[(.*?)\s+([\d\.]+)s\]\s+(.*)/);
            if (match) {
                const speaker = match[1];
                const timestamp = parseFloat(match[2]);
                const text = match[3];

                if (!speakerMap[speaker]) {
                    speakerMap[speaker] = speakerColors[colorIdx % speakerColors.length];
                    colorIdx++;
                }

                const div = document.createElement('div');
                div.className = `chat-line ${speakerMap[speaker]}`;
                div.innerHTML = `
                    <div class="chat-meta">
                        <span class="speaker-name">${speaker}</span>
                        <span class="timestamp">${formatTime(timestamp)}</span>
                    </div>
                    <div class="chat-text">${text}</div>
                `;
                container.appendChild(div);
            } else if (line.trim().length > 0) {
                // Unmapped speakers or extra info header
                const div = document.createElement('div');
                div.style.color = '#94a3b8';
                div.style.fontSize = '0.9rem';
                div.textContent = line;
                container.appendChild(div);
            }
        });

        // Store the raw transcript text for summary
        currentTranscriptText = result.text;
    }

    function formatTime(seconds) {
        const m = Math.floor(seconds / 60);
        const s = Math.floor(seconds % 60);
        return `${m}:${s.toString().padStart(2, '0')}`;
    }

    // --- Reset ---
    newBtn.addEventListener('click', () => {
        selectedFile = null;
        fileInput.value = '';
        dropzone.style.display = 'block';
        fileInfo.classList.add('hidden');
        currentTranscriptText = '';
        summaryPanel.classList.remove('visible');
        switchSection(resultSection, uploadSection);
    });

    // --- AI Summary ---
    summaryBtn.addEventListener('click', async () => {
        if (!currentTranscriptText.trim()) return;

        summaryBtn.disabled = true;
        summaryBtn.textContent = '⏳ Generating Summary...';
        summaryPanel.classList.remove('visible');

        try {
            const res = await fetch('/api/summary', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: currentTranscriptText })
            });
            const data = await res.json();

            if (data.summary) {
                let html = data.summary
                    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
                    .replace(/\n- /g, '\n• ')
                    .replace(/\n/g, '<br>');
                summaryContent.innerHTML = html;
                summaryPanel.classList.add('visible');
                window.scrollTo(0, document.body.scrollHeight);
            } else {
                summaryContent.textContent = 'Failed to generate summary.';
                summaryPanel.classList.add('visible');
            }
        } catch (err) {
            console.error('Summary error:', err);
            summaryContent.textContent = 'Error generating summary: ' + err.message;
            summaryPanel.classList.add('visible');
        } finally {
            summaryBtn.disabled = false;
            summaryBtn.textContent = '✨ Get AI Summary';
        }
    });

    function switchSection(hideElem, showElem) {
        hideElem.classList.add('hidden');
        setTimeout(() => {
            hideElem.classList.remove('active');
            showElem.classList.remove('hidden');
            setTimeout(() => showElem.classList.add('active'), 50);
        }, 300); // Wait for fade out
    }
});
