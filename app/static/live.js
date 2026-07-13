document.addEventListener('DOMContentLoaded', () => {
    const micBtn = document.getElementById('micBtn');
    const statusText = document.getElementById('status-text');
    const transcriptDiv = document.getElementById('transcript');
    const summaryBtn = document.getElementById('summaryBtn');
    const summaryPanel = document.getElementById('summaryPanel');
    const summaryContent = document.getElementById('summaryContent');

    let isRecording = false;
    let socket = null;
    let audioStream = null;
    let audioContext = null;
    let scriptProcessor = null;
    let fullTranscript = '';  // Accumulate all transcript text

    micBtn.addEventListener('click', async () => {
        if (!isRecording) {
            await startRecording();
        } else {
            stopRecording();
        }
    });

    async function startRecording() {
        try {
            audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            // Connect to WebSocket
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            socket = new WebSocket(`${protocol}//${window.location.host}/ws/live`);
            
            socket.onopen = () => {
                isRecording = true;
                micBtn.classList.add('recording');
                statusText.textContent = "Recording & Transcribing Live...";
                transcriptDiv.innerHTML = "";
                fullTranscript = '';
                summaryBtn.classList.remove('visible');
                summaryPanel.classList.remove('visible');

                audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
                const source = audioContext.createMediaStreamSource(audioStream);
                scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);

                const gainNode = audioContext.createGain();
                gainNode.gain.value = 0;
                
                source.connect(scriptProcessor);
                // Use MediaRecorder to chunk audio into valid files
                const recordChunk = () => {
                    if (!isRecording || socket.readyState !== WebSocket.OPEN) return;
                    
                    mediaRecorder = new MediaRecorder(audioStream, { mimeType: 'audio/webm' });
                    
                    mediaRecorder.ondataavailable = (event) => {
                        if (event.data.size > 0 && socket.readyState === WebSocket.OPEN) {
                            socket.send(event.data);
                        }
                    };
                    
                    mediaRecorder.start();
                    
                    setTimeout(() => {
                        if (mediaRecorder && mediaRecorder.state === 'recording') {
                            mediaRecorder.stop();
                        }
                        if (isRecording) {
                            recordChunk();
                        }
                    }, 3000); // 3 seconds per chunk
                };
                
                recordChunk();
                scriptProcessor.connect(gainNode);
                gainNode.connect(audioContext.destination);

                scriptProcessor.onaudioprocess = (e) => {
                    if (!isRecording || socket.readyState !== WebSocket.OPEN) return;
                };
            };

            socket.onmessage = (event) => {
                const text = event.data;
                if (text.trim()) {
                    // Accumulate full transcript
                    fullTranscript += text.trim() + ' ';

                    const span = document.createElement('span');
                    span.textContent = text.trim() + ' ';
                    span.style.opacity = '0';
                    span.style.animation = 'fadeIn 0.5s forwards';
                    transcriptDiv.appendChild(span);
                    window.scrollTo(0, document.body.scrollHeight);

                    // Show summary button once we have content
                    summaryBtn.classList.add('visible');
                }
            };

            socket.onerror = (error) => {
                console.error("WebSocket Error:", error);
                statusText.textContent = "Error connecting to server.";
                stopRecording();
            };

            socket.onclose = () => {
                if (isRecording) stopRecording();
            };

        } catch (err) {
            console.error("Mic access denied:", err);
            statusText.textContent = "Microphone access denied or unavailable.";
        }
    }

    function stopRecording() {
        isRecording = false;
        micBtn.classList.remove('recording');
        statusText.textContent = "Stopped. Click to start again.";

        if (scriptProcessor) {
            scriptProcessor.disconnect();
            scriptProcessor = null;
        }
        
        if (audioContext && audioContext.state !== 'closed') {
            audioContext.close();
        }
        
        if (audioStream) {
            audioStream.getTracks().forEach(track => track.stop());
        }

        if (socket && socket.readyState === WebSocket.OPEN) {
            socket.close();
        }
    }

    // --- AI Summary ---
    summaryBtn.addEventListener('click', async () => {
        if (!fullTranscript.trim()) return;

        summaryBtn.disabled = true;
        summaryBtn.textContent = '⏳ Generating Summary...';
        summaryPanel.classList.remove('visible');

        try {
            const res = await fetch('/api/summary', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: fullTranscript })
            });
            const data = await res.json();

            if (data.summary) {
                // Convert markdown-style bold to HTML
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
});
