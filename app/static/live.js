document.addEventListener('DOMContentLoaded', () => {
    const micBtn = document.getElementById('micBtn');
    const statusText = document.getElementById('status-text');
    const transcriptDiv = document.getElementById('transcript');

    let isRecording = false;
    let mediaRecorder = null;
    let socket = null;
    let audioStream = null;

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

                // Use MediaRecorder to chunk audio
                mediaRecorder = new MediaRecorder(audioStream, { mimeType: 'audio/webm' });
                
                mediaRecorder.ondataavailable = (event) => {
                    if (event.data.size > 0 && socket.readyState === WebSocket.OPEN) {
                        socket.send(event.data);
                    }
                };

                // Send chunks every 2 seconds
                mediaRecorder.start(2000);
            };

            socket.onmessage = (event) => {
                const text = event.data;
                const span = document.createElement('span');
                span.textContent = text + " ";
                transcriptDiv.appendChild(span);
                
                // Auto scroll down
                window.scrollTo(0, document.body.scrollHeight);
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

        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            mediaRecorder.stop();
        }
        
        if (audioStream) {
            audioStream.getTracks().forEach(track => track.stop());
        }

        if (socket && socket.readyState === WebSocket.OPEN) {
            socket.close();
        }
    }
});
