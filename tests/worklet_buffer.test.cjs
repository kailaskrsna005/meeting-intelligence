const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const hook = fs.readFileSync('bot/capture_hook.js', 'utf8');
function setup() {
  const messages = [];
  let Processor;
  const scope = {
    sampleRate: 48000, currentFrame: 0,
    AudioWorkletProcessor: class {
      constructor() { this.port = {postMessage: m => messages.push(m)}; }
    },
    registerProcessor: (_, klass) => { Processor = klass; }
  };
  vm.runInNewContext(hook.slice(hook.indexOf('  function pcmModule()'),
    hook.indexOf('  async function captureDecoder')) + '\npcmModule();', scope);
  const processor = new Processor();
  function feed(count) {
    const data = new Float32Array(128).fill(.2);
    for (let i=0; i<count; i++) {
      processor.process([[data]]);
      scope.currentFrame += 128;
    }
  }
  return {messages, processor, feed};
}
test('audio rendering preserves samples and flushes the partial tail', () => {
  const {messages, processor, feed} = setup();
  feed(1000);
  processor.port.onmessage({data:'stop'});
  const chunks = messages.filter(m => m.data);
  assert.equal(chunks.reduce((n, m) => n+m.data.length, 0), 128000);
  let end = 0;
  for (const m of chunks) { assert.equal(m.start,end); end+=m.data.length; }
  assert.equal(messages.at(-1).stopped,true);
});
test('blocked bridge is bounded and overflow is reported at shutdown', () => {
  const {messages, processor, feed} = setup();
  feed(8000);
  processor.port.onmessage({data:'stop'});
  assert.equal(messages.filter(m=>m.data).length,64);
  assert.equal(messages.at(-1).dropped,8000*128-64*12000);
});
