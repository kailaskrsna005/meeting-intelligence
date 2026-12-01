// Inject before navigation. Track IDs are transport IDs, NOT participant IDs.
(() => {
  if (window.__meetIntelHooked__) return;
  window.__meetIntelHooked__ = true;
  const Original = window.RTCPeerConnection, seen = new Set(), pipelines = [], pending = new Set();
  let stopped = false;
  let decodedPlaybackAvailable = false;
  const elements = [], videoTimers = [];
  const clock = () => performance.timeOrigin + performance.now();
  // Identity telemetry must survive switching audio capture to neteq playback.
  const audioReceivers = new Set();
  function send(fn, ...args) {
    const promise = Promise.resolve(fn(...args));
    pending.add(promise);
    promise.catch(console.error).finally(() => pending.delete(promise));
    return promise;
  }
  const error = (id, message) => send(window.__onTrackError__, id, String(message));
  let activityBusy = false;
  videoTimers.push(setInterval(() => {
    if (stopped || activityBusy || !window.__onSpeakerActivity__) return;
    const sources = [];
    for (const receiver of audioReceivers) {
      if (receiver.track.readyState === 'ended') { audioReceivers.delete(receiver); continue; }
      try {
        const contributing = receiver.getContributingSources();
        const entries = contributing.length ? contributing : receiver.getSynchronizationSources();
        for (const s of entries) {
          const age = performance.now() - s.timestamp;
          if (age >= 0 && age <= 300 && Number.isFinite(s.audioLevel) && s.audioLevel >= .01)
            sources.push({source: String(s.source), audio_level: s.audioLevel});
        }
      } catch (_) { /* An unavailable receiver contributes no identity evidence. */ }
    }
    // Only explicit speaking attributes; tile borders, ordering and names are
    // not identity signals. Unsupported Meet layouts safely yield no DOM data.
    const dom = new Set();
    for (const node of document.querySelectorAll('[data-is-speaking="true"]')) {
      const tile = node.closest('[data-participant-id]');
      if (!tile || !tile.getClientRects().length || getComputedStyle(tile).visibility === 'hidden') continue;
      const pid = tile.getAttribute('data-participant-id');
      if (pid) dom.add(pid);
    }
    activityBusy = true;
    send(window.__onSpeakerActivity__, clock(), sources, [...dom]).finally(() => {activityBusy = false;});
  }, 250));
  function base64(bytes) {
    let binary = '';
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(binary);
  }
  let metadataQueue = Promise.resolve();
  const channels = new WeakSet();
  function observeChannel(channel) {
    if (channels.has(channel)) return;
    channels.add(channel);
    send(window.__onDiag__, 'metadata', JSON.stringify({channel: channel.label, state: channel.readyState}));
    if (!['collections', 'captions', 'captions_v2'].includes(channel.label)) return;
    channel.addEventListener('message', event => {
      metadataQueue = metadataQueue.then(async () => {
        const data = event.data instanceof Blob ? await event.data.arrayBuffer() : event.data;
        if (data instanceof ArrayBuffer && !stopped)
          await send(window.__onMetadata__, channel.label, base64(new Uint8Array(data)), clock());
      }).catch(e => console.error('Metadata:', e));
    });
  }
  const fetchOriginal = window.fetch;
  window.fetch = async function(...args) {
    const response = await fetchOriginal.apply(this, args);
    if (response.url.includes('/google.rtc.meetings.v1.MeetingSpaceService/SyncMeetingSpaceCollections')) {
      const copy = response.clone();
      metadataQueue = metadataQueue.then(async () => {
        const body = (await copy.text()).trim();
        if (!stopped) await send(window.__onMetadata__, 'roster', body, clock());
      }).catch(e => console.error('Roster:', e));
    }
    return response;
  };
  function captureVideo(event) {
    const video = document.createElement('video');
    video.muted = true; video.autoplay = true; video.playsInline = true;
    video.srcObject = new MediaStream([event.track]);
    video.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none';
    (document.body || document.documentElement).appendChild(video);
    elements.push(video);
    video.play().catch(console.error);
    const canvas = document.createElement('canvas');
    let busy = false;
    const timer = setInterval(async () => {
      if (stopped || busy || video.readyState < 2 || event.track.muted || !video.videoWidth) return;
      busy = true;
      try {
        // Use Meet's actual video element ownership, never tile order or face guesses.
        // The receiver consumer we create below has no data-participant-id ancestor.
        const owners = new Set();
        for (const visible of document.querySelectorAll('[data-participant-id] video')) {
          if (visible.srcObject?.getVideoTracks?.().some(t => t.id === event.track.id)) {
            const pid = visible.closest('[data-participant-id]')?.getAttribute('data-participant-id');
            if (pid) owners.add(pid);
          }
        }
        if (window.__onUiVideoIdentity__) await send(window.__onUiVideoIdentity__, event.track.id,
          owners.size === 1 ? [...owners][0] : null, clock());
        canvas.width = Math.min(640, video.videoWidth);
        canvas.height = Math.round(video.videoHeight * canvas.width / video.videoWidth);
        canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
        await send(window.__onVideoFrame__, event.track.id, event.streams[0]?.id || '', clock(),
                   canvas.toDataURL('image/jpeg', .8).split(',')[1]);
      } finally { busy = false; }
    }, 1000);
    videoTimers.push(timer);
  }
  // Meet may render a cloned/processed track whose ID differs from the receiver.
  // Sample the actual participant-owned element as an additional path. Python
  // requires this exact roster ID, excludes self/presentations, and de-duplicates
  // observations. A tile label or face resemblance alone never supplies a name.
  const uiVideoIds = new WeakMap();
  let nextUiVideo = 0, uiSampling = false;
  videoTimers.push(setInterval(async () => {
    if (stopped || uiSampling) return;
    uiSampling = true;
    try {
      for (const video of document.querySelectorAll('[data-participant-id] video')) {
        if (stopped) break;
        const pid = video.closest('[data-participant-id]')?.getAttribute('data-participant-id');
        const bounds = video.getBoundingClientRect();
        if (!pid || video.readyState < 2 || !video.videoWidth || !bounds.width || !bounds.height) continue;
        const tracks = video.srcObject?.getVideoTracks?.() || [];
        if (tracks.length && tracks.every(t => t.muted || t.readyState === 'ended' || !t.enabled)) continue;
        if (getComputedStyle(video).visibility === 'hidden') continue;
        if (!uiVideoIds.has(video)) uiVideoIds.set(video, `ui-video-${nextUiVideo++}`);
        const id = uiVideoIds.get(video), timestamp = clock();
        const canvas = document.createElement('canvas');
        canvas.width = Math.min(640, video.videoWidth);
        canvas.height = Math.round(video.videoHeight * canvas.width / video.videoWidth);
        try {
          canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
          const encoded = canvas.toDataURL('image/jpeg', .8).split(',')[1];
          await send(window.__onUiVideoIdentity__, id, pid, timestamp);
          if (!stopped) await send(window.__onVideoFrame__, id, '', timestamp, encoded);
        } catch (e) { if (!stopped) error(id, 'tile frame: ' + e); }
      }
    } finally { uiSampling = false; }
  }, 2000));
  async function capture(event) {
    const {track, receiver} = event;
    if (decodedPlaybackAvailable && event.capture_source !== 'meet_playback') return;
    if (track.kind !== 'audio' || seen.has(track.id)) return;
    seen.add(track.id);
    // A real playback consumer starts Chromium's remote-audio decoder.
    // Keep this unmuted: muting the element can bypass the renderer entirely.
    let playback = null;
    if (event.capture_source !== 'meet_playback') {
      playback = document.createElement('audio');
      playback.autoplay = true;
      playback.srcObject = new MediaStream([track]);
      (document.body || document.documentElement).appendChild(playback);
      playback.play().catch(e => error(track.id, 'playback: ' + e));
      elements.push(playback);
    }
    await send(window.__onNewTrack__, track.id, {
      stream_ids: event.streams.map(s => s.id), label: track.label,
      started_at_ms: clock(), identity_status: 'unresolved',
      capture_source: event.capture_source || 'webrtc_receiver', output_slot: event.output_slot ?? null
    });
    let frames = 0, nonzero = 0, firstMediaUs = null, firstWallMs = null;
    let pieces = [], samples = 0, batchStartMs = null, batchRate = null, batchSources = [];
    let previousEndMs = null;
    async function flush() {
      if (!samples) return;
      const data = new Float32Array(samples);
      let offset = 0;
      for (const piece of pieces) { data.set(piece, offset); offset += piece.length; }
      const bytes = new Uint8Array(data.buffer);
      let binary = '';
      for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
      const payload = [track.id, btoa(binary), batchRate, samples, batchStartMs, batchSources];
      pieces = []; samples = 0;
      // Do not block the real-time reader on Python: TrackProcessor's small
      // queue otherwise discards frames while each bridge callback completes.
      // send() retains the promise so stop waits for all writes to finish.
      send(window.__onAudioChunk__, ...payload);
    }
    const abort = new AbortController();
    const timer = setInterval(async () => {
      try {
        if (!receiver) {
          send(window.__onDiag__, track.id, JSON.stringify({frames, nonzero_frames: nonzero,
            capture_source: event.capture_source, output_slot: event.output_slot,
            muted: track.muted, enabled: track.enabled, state: track.readyState}));
          return;
        }
        const stats = await receiver.getStats();
        for (const r of stats.values()) {
          if (r.type === 'inbound-rtp' && r.kind === 'audio') send(window.__onDiag__, track.id, JSON.stringify({
            frames, nonzero_frames: nonzero, bytes_received: r.bytesReceived,
            audio_level: r.audioLevel, total_audio_energy: r.totalAudioEnergy,
            concealed_samples: r.concealedSamples, muted: track.muted,
            enabled: track.enabled, state: track.readyState,
            packets_received: r.packetsReceived, packets_lost: r.packetsLost,
            total_samples_received: r.totalSamplesReceived,
            jitter_buffer_emitted_count: r.jitterBufferEmittedCount,
            silent_concealed_samples: r.silentConcealedSamples,
            decoder: r.decoderImplementation, codec: stats.get(r.codecId)?.mimeType,
            playback_paused: playback.paused, playback_muted: playback.muted,
            playback_ready_state: playback.readyState, playback_time: playback.currentTime,
            contributing_sources: receiver.getContributingSources().map(s => ({source: String(s.source), audio_level: s.audioLevel}))
          }));
        }
      } catch (e) { if (!stopped) error(track.id, 'stats: ' + e); }
    }, 3000);
    try {
      if (decodedPlaybackAvailable && event.capture_source !== 'meet_playback') {
        clearInterval(timer);
        if (playback) { playback.pause(); playback.srcObject = null; playback.remove(); }
        return;
      }
      if (typeof MediaStreamTrackProcessor === 'undefined') throw new Error('Audio track processor is unavailable in this browser');
      const processor = new MediaStreamTrackProcessor({track});
      const done = processor.readable.pipeTo(new WritableStream({
        async write(frame) {
          try {
            if (stopped) return;
            const count = frame.numberOfFrames, rate = frame.sampleRate;
            if (firstMediaUs === null) {
              firstMediaUs = frame.timestamp;
              firstWallMs = clock() - count / rate * 1000;
            }
            // Anchor once to shared browser clock, then use media time.
            const startMs = firstWallMs + (frame.timestamp - firstMediaUs) / 1000;
            const data = new Float32Array(count), channel = new Float32Array(count);
            for (let c = 0; c < frame.numberOfChannels; c++) {
              frame.copyTo(channel, {planeIndex: c, format: 'f32-planar'});
              for (let i = 0; i < count; i++) data[i] += channel[i] / frame.numberOfChannels;
            }
            frames++;
            if (data.some(x => x !== 0)) nonzero++;
            let sources = (receiver?.getContributingSources() || []).map(s => ({
              source: String(s.source), audio_level: s.audioLevel ?? null,
              fresh: Math.abs(performance.now() - s.timestamp) < 300
            }));
            // Some calls expose participant stream IDs directly. The Python
            // side still requires an explicit metadata match; no ID inference.
            if (!sources.length && event.streams.length === 1) {
              const rms = Math.sqrt(data.reduce((sum, value) => sum + value * value, 0) / count);
              sources = [{source: event.streams[0].id, audio_level: rms, fresh: true, kind: 'stream_id'}];
            }
            const sourceKey = entries => JSON.stringify(entries.filter(s => s.fresh && (s.audio_level || 0) >= .01).map(s => s.source));
            const changed = batchRate !== rate ||
              (event.capture_source !== 'meet_playback' && sourceKey(sources) !== sourceKey(batchSources)) ||
              (previousEndMs !== null && Math.abs(startMs - previousEndMs) > 25);
            if (samples && changed) await flush();
            if (!samples) { batchStartMs = startMs; batchRate = rate; batchSources = sources; }
            pieces.push(data); samples += count; previousEndMs = startMs + count / rate * 1000;
            // Preserve zero frames. Batch bridge traffic instead of deleting silence.
            if (samples >= rate / 4) await flush();
          } catch (e) { await error(track.id, 'frame: ' + e); }
          finally { frame.close(); }
        }
      }), {signal: abort.signal}).catch(e => {
        if (e.name !== 'AbortError') return error(track.id, 'pipeline: ' + e);
      });
      pipelines.push({abort, done, flush, timer, source: event.capture_source || 'webrtc_receiver', playback});
    } catch (e) { clearInterval(timer); await error(track.id, 'setup: ' + e); }
  }
  // Capture decoder output on the audio rendering thread, not the page's
  // small TrackProcessor queue. At most 16 seconds may await bridge ACKs.
  const workletModules = new WeakMap();
  function pcmModule() {
    class PCM extends AudioWorkletProcessor {
      constructor() {
        super(); this.buffer = new Float32Array(sampleRate / 4);
        this.used = 0; this.start = 0; this.outstanding = 0; this.dropped = 0;
        this.port.onmessage = e => {
          if (e.data === 'ack') this.outstanding = Math.max(0, this.outstanding - 1);
          if (e.data === 'stop') { this.flush(); this.port.postMessage({stopped:true, dropped:this.dropped}); this.ended = true; }
        };
      }
      flush() {
        if (!this.used) return;
        if (this.outstanding < 64) {
          const data = this.buffer.slice(0, this.used);
          this.port.postMessage({data, start:this.start, dropped:this.dropped}, [data.buffer]);
          this.outstanding++; this.dropped = 0;
        } else this.dropped += this.used;
        this.used = 0;
      }
      process(inputs) {
        if (this.ended) return false;
        const channels = inputs[0];
        if (!channels?.length) return true;
        for (let i=0; i<channels[0].length; i++) {
          if (!this.used) this.start = currentFrame + i;
          let v=0; for (const c of channels) v += c[i] / channels.length;
          this.buffer[this.used++] = v;
          if (this.used === this.buffer.length) this.flush();
        }
        return true;
      }
    }
    registerProcessor('meetintel-pcm', PCM);
  }
  async function captureDecoder(node, destination, slot, connect) {
    const context = node.context, track = destination.stream.getAudioTracks()[0];
    if (!track || seen.has(track.id)) return;
    seen.add(track.id);
    if (!workletModules.has(context)) {
      const url = URL.createObjectURL(new Blob(['('+pcmModule.toString()+')()'], {type:'text/javascript'}));
      workletModules.set(context, context.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url)));
    }
    await workletModules.get(context);
    await send(window.__onNewTrack__, track.id, {stream_ids:[destination.stream.id],
      label:track.label, started_at_ms:clock(), capture_source:'meet_playback', output_slot:slot});
    const tap = new AudioWorkletNode(context, 'meetintel-pcm');
    const epoch = clock() - context.currentTime * 1000;
    let writes = Promise.resolve(), finish;
    const done = new Promise(resolve => {finish=resolve;});
    tap.port.onmessage = e => {
      if (e.data.stopped) {
        if (e.data.dropped) writes = writes.then(() => error(track.id, 'Audio bridge overflow: '+e.data.dropped+' samples lost'));
        writes.finally(finish); return;
      }
      const {data,start,dropped} = e.data;
      writes = writes.then(async () => {
        if (dropped) await error(track.id, 'Audio bridge overflow: '+dropped+' samples lost');
        const rms = Math.sqrt(data.reduce((sum, x) => sum + x*x, 0)/data.length);
        await send(window.__onAudioChunk__, track.id, base64(new Uint8Array(data.buffer)),
          context.sampleRate, data.length, epoch + start/context.sampleRate*1000,
          [{source:destination.stream.id, audio_level:rms, fresh:true, kind:'stream_id'}]);
      }).catch(e => error(track.id, e)).finally(() => tap.port.postMessage('ack'));
    };
    // Tap output is silent; keep it pulled without replaying meeting audio.
    Reflect.apply(connect, node, [tap, slot]);
    Reflect.apply(connect, tap, [context.destination]);
    pipelines.push({source:'meet_playback', timer:null,
      abort:{abort:() => tap.port.postMessage('stop')}, done,
      flush:async () => { await writes; tap.disconnect(); }});
  }
  // Observed on the live Meet: native receiver tracks contained zeros, while
  // neteq-processor played decoded speech through three MediaStream destinations.
  // Observe those existing outputs without changing Meet's graph or replaying
  // the audio a second time. Output slots are transport slots, NOT people.
  const decoderNodes = new WeakMap();
  if (window.AudioWorkletNode && window.AudioNode) {
    const Worklet = window.AudioWorkletNode;
    window.AudioWorkletNode = new Proxy(Worklet, {construct(target, args) {
      const node = Reflect.construct(target, args);
      if (args[1] === 'neteq-processor') {
        decodedPlaybackAvailable = true;
        decoderNodes.set(node, new Set());
        for (const pipeline of pipelines) if (pipeline.source === 'webrtc_receiver') {
          pipeline.abort.abort(); clearInterval(pipeline.timer);
          if (pipeline.playback) {
            pipeline.playback.pause(); pipeline.playback.srcObject = null; pipeline.playback.remove();
          }
        }
      }
      return node;
    }});
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function(...args) {
      const result = Reflect.apply(connect, this, args);
      const slots = decoderNodes.get(this), destination = args[0], slot = args[1] ?? 0;
      if (!stopped && slots && !slots.has(slot) && destination instanceof MediaStreamAudioDestinationNode) {
        slots.add(slot);
        captureDecoder(this, destination, slot, connect)
          .catch(err => error('playback-'+slot, 'Audio worklet setup failed: '+err));
      }
      return result;
    };
  }
  window.RTCPeerConnection = new Proxy(Original, {
    construct(target, args) {
      const pc = Reflect.construct(target, args);
      pc.addEventListener('track', e => {
        if (e.track.kind === 'video') { /* Named UI tiles are sampled below. */ }
        else {
          audioReceivers.add(e.receiver);
          capture(e).catch(err => error(e.track.id, err));
        }
      });
      pc.addEventListener('datachannel', e => observeChannel(e.channel));
      const createChannel = pc.createDataChannel.bind(pc);
      pc.createDataChannel = (...params) => { const ch = createChannel(...params); observeChannel(ch); return ch; };
      return pc;
    }
  });
  window.__meetIntelStop__ = async () => {
    stopped = true;
    for (const timer of videoTimers) clearInterval(timer);
    for (const p of pipelines) { clearInterval(p.timer); p.abort.abort(); }
    await Promise.allSettled(pipelines.map(p => p.done));
    await Promise.allSettled(pipelines.map(p => p.flush()));
    await metadataQueue;
    await Promise.allSettled([...pending]);
    for (const element of elements) { element.pause(); element.srcObject = null; element.remove(); }
    return {tracks: seen.size};
  };
})();
