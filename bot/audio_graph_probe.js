// Read-only graph instrumentation: records topology, never audio samples.
(() => {
  const nodes = new Map(), contexts = new Set(), edges = [], worklets = [];
  function describe(node) {
    if (!nodes.has(node)) nodes.set(node, nodes.size);
    if (node.context) contexts.add(node.context);
    return {
      id: nodes.get(node), type: node.constructor?.name,
      inputs: node.numberOfInputs, outputs: node.numberOfOutputs,
      channels: node.channelCount,
      context_state: node.context?.state,
      tracks: node.mediaStream?.getTracks().map(t => ({id: t.id, kind: t.kind, enabled: t.enabled}))
    };
  }
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function(...args) {
    const result = Reflect.apply(connect, this, args);
    if (edges.length < 1000) edges.push({from: describe(this).id, to: describe(args[0]).id,
                                      output: args[1] ?? 0, input: args[2] ?? 0});
    return result;
  };
  for (const name of ['AudioContext', 'webkitAudioContext']) {
    const Original = window[name];
    if (!Original) continue;
    window[name] = new Proxy(Original, {construct(target, args) {
      const context = Reflect.construct(target, args);
      contexts.add(context); describe(context.destination);
      return context;
    }});
  }
  if (window.AudioWorkletNode) {
    const Original = window.AudioWorkletNode;
    window.AudioWorkletNode = new Proxy(Original, {construct(target, args) {
      const node = Reflect.construct(target, args);
      worklets.push({id: describe(node).id, processor: String(args[1])});
      return node;
    }});
  }
  window.__inspectAudioGraph = () => ({
    nodes: [...nodes.keys()].map(describe), edges, worklets,
    contexts: [...contexts].map(c => ({state: c.state, sample_rate: c.sampleRate, time: c.currentTime})),
    elements: [...document.querySelectorAll('audio,video')].map(e => ({
      tag: e.tagName, muted: e.muted, paused: e.paused, volume: e.volume,
      ready_state: e.readyState, time: e.currentTime,
      tracks: e.srcObject?.getTracks?.().map(t => ({id: t.id, kind: t.kind, enabled: t.enabled}))
    }))
  });
})();
