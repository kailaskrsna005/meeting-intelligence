// Offline controller regressions: no browser, microphones or cloud providers.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
function harness() {
  const elements = new Map();
  function element() { return {value:'',checked:false,hidden:false,children:[],listeners:{},
    addEventListener(name,fn){this.listeners[name]=fn;},replaceChildren(){this.children=[];},append(...items){this.children.push(...items);},setAttribute(){}}; }
  const doc = {getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},createElement:element};
  let handler = async url => url.endsWith('/status')?{state:'idle',stage:'Ready'}:[];
  const context = vm.createContext({document:doc,Image:class {},window:{addEventListener(){}},
    structuredClone,setTimeout(){},fetch:async url=>({ok:true,json:()=>handler(url)})});
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../app/static/desktop.js'),'utf8'),context);
  return {run:code=>vm.runInContext(code,context),el:id=>doc.getElementById(id),setHandler:fn=>handler=fn};
}
function meeting(id) {return {id,status:{state:'done',stage:'Ready',report_url:'/report/'+id},
  manifest:{duration:12.7,frames:[],tracks:{}},transcript:{rows:[],regions:[],require_faces:false}};}

test('changing retry settings does not masquerade as unsaved transcript edits',()=>{
  const h=harness();
  h.el('review').listeners.input({target:{closest:()=>({})}});
  assert.equal(h.run('dirty'),false);
  h.el('review').listeners.input({target:{closest:()=>null}});
  assert.equal(h.run('dirty'),true);
});

test('saved speech settings load independently from new recording settings',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.el('record-language').value='en';h.el('record-voices').value='';h.el('record-terms').value='';
  h.setHandler(url=>({...meeting('first'),transcription_options:{language:'en-hi',remote_speakers:2,keyterms:['Acme','ICP']}}));
  await h.run("select('first')");
  assert.equal(h.el('retry-language').value,'en-hi');
  assert.equal(h.run("asrSettings('retry').remote_speakers"),2);
  assert.equal(h.run("asrSettings('retry').keyterms.join('|')"),'Acme|ICP');
  assert.equal(h.el('record-language').value,'en');
});
test('poll keeps selected report and downloads together',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.setHandler(async url=>url.endsWith('/status')?{state:'done',id:'other',report_url:'/report/other'}:url.endsWith('/sessions')?[]:meeting('selected'));
  await h.run("select('selected')");await h.run('poll()');
  assert.equal(h.el('report').href,'/report/selected');
  assert.ok(h.el('download-links').children.every(a=>a.href.includes('/selected/')));
});
test('latest selection wins when responses arrive out of order',async()=>{
  const h=harness();await new Promise(setImmediate);
  let resolveFirst;
  h.setHandler(url=>url.endsWith('/first')?new Promise(resolve=>resolveFirst=resolve):meeting('second'));
  const first=h.run("select('first')");await Promise.resolve();
  await h.run("select('second')");resolveFirst(meeting('first'));await first;
  assert.equal(h.el('review-title').textContent,'Review · second');
});
test('review drafts, face opt-out and fractional duration survive selection',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.setHandler(async url=>meeting(url.split('/').pop()));
  await h.run("select('first')");
  assert.equal(h.el('require-faces').checked,false);
  assert.equal(h.el('until').value,12.7);
  h.run("rows=[{id:0,start:0,end:1,speaker:'A',name:'Alice',text:'draft'}];dirty=true");
  await h.run("select('second')");await h.run("select('first')");
  assert.equal(h.run('rows[0].text'),'draft');
});

test('report edits survive switching meetings and hide exports until saved',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.setHandler(url=>({...meeting(url.split('/').pop()),report_review:{revision:'r1',approved:true,summary:'Draft',decisions:['Proposal'],action_items:[],pending_topics:[],warnings:[]}}));
  await h.run("select('first')");assert.equal(h.el('final-downloads').children.length,6);
  h.el('edit-decisions').value='';h.el('edit-decisions').oninput();
  assert.equal(h.el('final-downloads').children.length,0);
  await h.run("select('second')");await h.run("select('first')");
  assert.equal(h.el('edit-decisions').value,'');assert.equal(h.el('confirm-export').checked,false);
  assert.equal(h.run('finalDirty'),true);
});
test('export confirmation sends reviewed fields and keeps transcript edits gated',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.setHandler(url=>({...meeting('first'),report_review:{revision:'r1',approved:false,summary:'Draft',decisions:[],action_items:[],pending_topics:[],warnings:[]}}));
  await h.run("select('first')");h.el('confirm-export').checked=true;h.run('dirty=true');
  await h.el('save-export').onclick();assert.match(h.el('error').textContent,/Save transcript/);
});
test('listen uses track offset and stops at the selected turn end',async()=>{
  const h=harness();await new Promise(setImmediate);
  h.setHandler(url=>({...meeting('first'),manifest:{duration:12,frames:[],tracks:{remote:{offset:2}}}}));
  await h.run("select('first')");const player=h.el('player');let pauses=0;player.pause=()=>pauses++;player.play=()=>Promise.resolve();
  h.run("listen({track:'remote',start:5,end:7})");player.onloadedmetadata();assert.equal(player.currentTime,3);
  player.currentTime=5;player.ontimeupdate();assert.equal(pauses,2);assert.equal(player.ontimeupdate,null);
});
