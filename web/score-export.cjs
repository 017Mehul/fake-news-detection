/* Offline, no-network adapter for the exact shipped browser entry point. */
const {createHash} = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

async function loadExport() {
  const model = fs.readFileSync(path.join(__dirname,"model/model.json"));
  const hash = createHash("sha256").update(model).digest();
  const declared = fs.readFileSync(path.join(__dirname,"config.js"),"utf8")
    .match(/sha256-[A-Za-z0-9+/]{43}=/)?.[0];
  if (declared !== "sha256-" + hash.toString("base64")) {
    throw new Error("Shipped model does not match browser integrity metadata.");
  }
  const node = {addEventListener(){},querySelector(){return this;},querySelectorAll(){return [];}};
  const context = vm.createContext({
    window:{NEWS_MODEL_INTEGRITY:declared},
    TextDecoder,AbortSignal,
    document:{querySelector:()=>node,querySelectorAll:()=>[]},
    fetch:async (url, args)=>{
      if (url !== "./model/model.json" || args.integrity !== declared || args.body !== undefined)
        throw new Error("Unexpected browser inference request.");
      return new Response(model);
    }
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,"script.js"),"utf8"),context);
  const loaded = await context.loadBrowserModel();
  const policy = require("./decision.js");
  const scorer = text => {
    if (typeof text !== "string") throw new Error("Expected article string.");
    const input = text.trim();
    if (!input || input.length > 5000) return null;
    const prediction = context.predictInBrowser(input,loaded);
    return policy.review(prediction).score === null ? null : prediction.prediction === "FAKE" ? 1 : 0;
  };
  return {sha256:hash.toString("hex"),score:scorer};
}

if (require.main === module) {
  loadExport().then(({sha256,score})=>{
    const lines = require("node:readline").createInterface({input:process.stdin,crlfDelay:Infinity});
    console.log(JSON.stringify({sha256}));
    lines.on("line", line=>{
      try { console.log(JSON.stringify(score(JSON.parse(line)))); }
      catch (e) { console.error("An input row could not be scored."); process.exitCode=1; lines.close(); }
    });
  }).catch(error=>{ console.error(error.message); process.exitCode=1; });
}
module.exports={loadExport};
