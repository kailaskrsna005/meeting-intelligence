const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
function harness() {
  const elements = new Map();
  const element = () => ({value:'',hidden:false,children:[],attributes:{},
    append(...items){this.children.push(...items)},replaceChildren(){this.children=[]},
    querySelectorAll(){return []},setAttribute(k,v){this.attributes[k]=v},removeAttribute(k){delete this[k]}});
  const el = id => {if(!elements.has(id))elements.set(id,element());return elements.get(id)};
  let handler = async url => url.endsWith('/status')?{state:'idle'}:[];
  const context = vm.createContext({document:{getElementById:el,createElement:element},
    Option:class{},AbortController,clearTimeout(){},setTimeout(){},fetch:async (url,options)=>({ok:true,json:()=>handler(url,options)})});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../app/static/meet.js'),'utf8'),context);
  return {el,run:s=>vm.runInContext(s,context),handle:fn=>handler=fn};
}
const detail = report => ({manifest:{started_at_ms:0,ended_at_ms:180000,usable_audio:true,participants:[],tracks:[]},quality:{checks:[]},report});
test('completed processing automatically selects and displays report; no-report selection clears it',async()=>{
  const h=harness(); await new Promise(setImmediate);
  h.handle(async url=>url.endsWith('/status')?{state:'done',capture_id:'123'}:url.endsWith('/captures')?[]:detail({transcript:'hello'}));
  await h.run('poll()');
  assert.equal(h.el('report-preview').hidden,false);
  assert.match(h.el('report-preview').src,/123\/download\/report.html/);
  assert.equal(h.el('stage').textContent,'Your report is ready');
  h.handle(async url=>url.endsWith('/captures')?[]:detail(null));
  await h.run("select('456')");
  assert.equal(h.el('report-preview').hidden,true);
  assert.equal(h.el('report-preview').src,undefined);
});
test('join submits selected duration once and locks controls before response',async()=>{
  const h=harness();await new Promise(setImmediate);
  let release, calls=0;
  h.handle(async (url,options)=>{if(url.includes('/preflight'))return {ready:true};calls++;assert.equal(JSON.parse(options.body).duration,300);return new Promise(resolve=>release=resolve)});
  h.el('url').value='https://meet.google.com/abc-defg-hij';h.el('duration').value='300';h.el('provider').value='deepgram';
  const first=h.el('join').onsubmit();
  assert.equal(h.el('start').disabled,true);
  await new Promise(setImmediate);
  await h.el('join').onsubmit();assert.equal(calls,1);
  release({ok:true});await first;
});
test('missing setup prevents joining and restores controls',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.handle(async url=>{assert.match(url,/preflight/);return {ready:false,checks:[{state:'missing',label:'Transcription configuration'}]}});
  await h.el('join').onsubmit();
  assert.equal(h.el('start').disabled,false);
  assert.match(h.el('error').textContent,/Transcription configuration/);
});
test('partial report shows a visible warning rather than hiding missing deliverables',async()=>{
  const h=harness();await new Promise(setImmediate);
  const data=detail({transcript:'hello'});data.quality.checks=[{state:'missing',label:'Summary, decisions and tasks'}];
  h.handle(async url=>url.endsWith('/captures')?[]:data);
  await h.run("select('123')");
  assert.equal(h.el('report-alert').hidden,false);
  assert.match(h.el('report-alert').textContent,/Report incomplete/);
});

test('successful polling clears only its own connection error',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.handle(async()=>{throw Error('offline')});await h.run('poll()');
  assert.match(h.el('error').textContent,/Could not refresh/);
  h.handle(async url=>url.endsWith('/status')?{state:'idle'}:[]);await h.run('poll()');
  assert.equal(h.el('error').hidden,true);
  h.run("error('Review must be confirmed')");await h.run('poll()');
  assert.equal(h.el('error').textContent,'Review must be confirmed');
});

test('complete report has an explicit attachment download',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.handle(async url=>url.endsWith('/captures')?[]:detail({transcript:'hello'}));
  await h.run("select('123')");
  const link=h.el('downloads').children.find(e=>e.textContent==='Download report');
  assert.equal(link.href,'/api/bot/captures/123/download/report.html?attachment=1');
  assert.equal(link.attributes.download,'report.html');
});
