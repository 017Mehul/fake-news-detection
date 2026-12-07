const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const source = readFileSync(path.join(__dirname,"../script.js"),"utf8");
const policy = require("../decision.js");
const {createHash} = require("node:crypto");
const config = readFileSync(path.join(__dirname,"../config.js"),"utf8");
const expectedIntegrity = config.match(/sha256-[A-Za-z0-9+/]{43}=/)[0];
function browser({firstOversized=false, firstDownload}={}) {
  const nodes = new Map();
  function get(key) {
    if(!nodes.has(key)) nodes.set(key,{hidden:true,textContent:"",events:{},
      replaceChildren(){this.textContent="";},
      addEventListener(event,callback){this.events[event]=callback;},
      querySelector:get,querySelectorAll(){return [];},scrollIntoView(){},
      classList:{toggle(){},remove(){}}
    });
    return nodes.get(key);
  }
  const downloads=[];
  const model={format_version:1,model_type:"tfidf_logistic_regression",
    vocabulary:{official:0,records:1,published:2},idf:[1,1,1],coefficient:[-4,-4,-4],
    intercept:5,ngram_range:[1,1],norm:"l2"};
  vm.runInNewContext(source,{
    window:{NewsReviewPolicy:policy,NEWS_MODEL_INTEGRITY:expectedIntegrity},
    TextDecoder,AbortSignal,
    document:{querySelector:get,querySelectorAll(){return [];}},
    async fetch(url,options) {
      downloads.push({url,...JSON.parse(JSON.stringify(options))});
      if(downloads.length===1 && firstDownload)await firstDownload;
      const headers = firstOversized && downloads.length===1 ? {"content-length":"5000000"} : {};
      return new Response(JSON.stringify(model), {headers});
    }
  });
  return {get,downloads,async submit(value){
    get("#news-text").value=value;
    await get("#news-form").events.submit({preventDefault(){}});
  }};
}
test("unrecognized input through form never becomes a confident label", async () => {
  const ui=browser();
  await ui.submit("unfamiliar somenovel constructor");
  assert.equal(ui.get("#result-label").textContent,"Inconclusive");
  assert.equal(ui.downloads.length,1);
  assert.equal(ui.downloads[0].url,"./model/model.json");
  assert.equal(ui.downloads[0].mode,"same-origin");
  assert.equal(ui.downloads[0].redirect,"error");
  assert.equal(ui.downloads[0].credentials,"omit");
  assert.equal(ui.downloads[0].integrity,expectedIntegrity);
  assert.equal(ui.downloads[0].body,undefined);
});
test("recognized input through form yields a dataset label, without sending text", async () => {
  const ui=browser();
  await ui.submit("The official records are published.");
  assert.match(ui.get("#result-label").textContent,/dataset.*real/);
  assert.match(ui.get("#result-explanation").textContent,/does not establish/);
  assert.equal(ui.downloads.length,1);
  assert.equal(ui.downloads[0].url,"./model/model.json");
  assert.equal(ui.downloads[0].mode,"same-origin");
  assert.equal(ui.downloads[0].redirect,"error");
  assert.equal(ui.downloads[0].credentials,"omit");
  assert.equal(ui.downloads[0].integrity,expectedIntegrity);
  assert.equal(ui.downloads[0].body,undefined);
});
test("model delivery fails closed and permits a clean retry", async () => {
  const ui=browser({firstOversized:true});
  await ui.submit("The official records are published.");
  assert.equal(ui.get("#result-label").textContent,"Model unavailable");
  await ui.submit("The official records are published.");
  assert.match(ui.get("#result-label").textContent,/dataset.*real/);
  assert.equal(ui.downloads.length,2);
});
test("shipped model matches integrity and CSP forbids outside connections and form submission", () => {
  const model = readFileSync(path.join(__dirname,"../model/model.json"));
  assert.equal(expectedIntegrity,"sha256-"+createHash("sha256").update(model).digest("base64"));
  const html = readFileSync(path.join(__dirname,"../index.html"),"utf8");
  assert.match(html,/connect-src 'self'/);
  assert.match(html,/form-action 'none'/);
  assert.doesNotMatch(html,/<(?:script|link)[^>]+(?:src|href)="https?:/);
});

test("an edit during model download discards the obsolete result and allows a fresh submit", async () => {
  let resume;
  const firstDownload=new Promise(resolve=>{resume=resolve;});
  const ui=browser({firstDownload});
  const first=ui.submit("The official records are published.");
  ui.get("#news-text").value="unfamiliar somenovel labels";
  ui.get("#news-text").events.input();
  await ui.submit("unfamiliar somenovel labels");
  assert.equal(ui.get("#result-content").hidden,true);
  resume();
  await first;
  assert.equal(ui.get("#result-content").hidden,true);
  await ui.submit("unfamiliar somenovel labels");
  assert.equal(ui.get("#result-label").textContent,"Inconclusive");
  assert.equal(ui.downloads.length,1);
});
