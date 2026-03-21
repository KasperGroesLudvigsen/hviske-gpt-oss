curl -X POST "http://localhost:8888/transcribe" \
     -H "Accept: application/json" \s
     -F "audio=@test.wav;type=audio/wav"