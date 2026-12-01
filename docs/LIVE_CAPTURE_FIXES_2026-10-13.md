# Live recording fixes — 13 October 2026

The live Google Meet revealed failures that saved-file tests did not exercise.

Fixed:
- Slow screenshots/JPEG writes ran on the audio-draining loop. They now use one bounded background worker with at most one outstanding screenshot.
- WAV headers were rewritten on every small packet. Audio now uses raw frame writes; the WAV header is finalized on close.
- A continuously busy input could monopolize queue draining. Each input processes a bounded snapshot, allowing the other input and stop checks to run.
- Audio buffers now hold up to 1,024 packets per track. Overflow still fails explicitly; it is not silently discarded.
- Recording workers run at normal priority; analysis remains below normal priority.
- Atomic JSON replacement could fail because a Windows reader or OneDrive briefly held the destination. Unique temporary files and bounded PermissionError retries now preserve atomic writes.
- Added exact-name WASAPI output/microphone selection. Missing or ambiguous endpoints fail rather than silently recording another device. PortAudio indices are resolved afresh.

Observed hardware results:
- Earlier controlled playback captured both tracks with non-silent signals, and the remote track correlated 0.947 with the known playback. This is signal verification, not speech recognition accuracy.
- Live sample hardware_smoke_1791911578 completed successfully with 9 screenshots and both audio tracks. Meeting track: 17.45 seconds, RMS 3658.5. Laptop microphone: 17.38 seconds, RMS 1.75 (almost silent; user was listening).
- Current meeting output is Headphones (JLab GO Air Sport). Windows default microphone is Microphone Array (Realtek(R) Audio), while Headset (JLab GO Air Sport) is separately available. Wearing headphones does not automatically make the app select their microphone.
- The explicit headset test hardware_smoke_1791911802 completed successfully: JLab mic 22.72 seconds, RMS 680.47; JLab meeting output 22.85 seconds, RMS 1762.89; 12 screen samples; no worker failure; 83.5 MB peak worker-tree memory. This verifies both non-silent input tracks, not transcript contents or speaker attribution. Measurements are in validation.json and signal_check.json.

Verification: 62 full-suite Python tests and 3 JavaScript tests passed before the live load fixes. All 13 focused desktop tests passed after the atomic-write fix. No live audio or screenshots were uploaded.

Use the app's Refresh audio devices control and select the microphone and output used in Meet before recording. Keep the selected meeting screen visible. Camera-off participants cannot receive visual observations.
