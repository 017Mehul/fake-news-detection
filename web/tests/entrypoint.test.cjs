const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const source = readFileSync(path.join(__dirname,"../script.js"),"utf8");
const policy = require("../decision.js");
function browser() {
  const nodes = new Map();
  function get(key) {
    if(!nodes.has(key)) nodes.set(key,{hidden:true,textContent:"",events:{},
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
    window:{NewsReviewPolicy:policy},
    document:{querySelector:get,querySelectorAll(){return [];}},
    async fetch(...args){downloads.push(args);return {ok:true,async json(){return model;}};}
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
  assert.deepEqual(ui.downloads,[["./model/model.json"]]);
});
test("recognized input through form yields a dataset label, without sending text", async () => {
  const ui=browser();
  await ui.submit("The official records are published.");
  assert.match(ui.get("#result-label").textContent,/dataset.*real/);
  assert.match(ui.get("#result-explanation").textContent,/does not establish/);
  assert.deepEqual(ui.downloads,[["./model/model.json"]]);
});
