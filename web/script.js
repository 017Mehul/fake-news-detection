const form=document.querySelector("#news-form");
const textarea=document.querySelector("#news-text");
const count=document.querySelector("#char-count");
const resultEmpty=document.querySelector("#result-empty");
const resultContent=document.querySelector("#result-content");
const menuToggle=document.querySelector(".menu-toggle");
const nav=document.querySelector(".nav-links");
const MODEL_URL="./model/model.json";
const MAX_MODEL_BYTES=4*1024*1024;
let browserModelPromise=null;
let inputRevision=0;
let pending=false;
const examples={
 politics:"The election commission announced the final results after completing its verification process. Officials said the published figures are available for public review, and independent observers have been invited to examine the records.",
 technology:"Researchers have introduced a new battery prototype in a laboratory demonstration. The team says further testing, independent replication, and large-scale manufacturing studies are needed before commercial use can be assessed.",
 health:"A new health study reports an association between a lifestyle factor and a measured outcome. The authors caution that the results do not establish causation and recommend additional research before changing public health guidance.",
 entertainment:"The production studio has announced its upcoming release schedule. The dates and details were shared in an official statement, with further information expected through the studio's verified channels."
};
textarea.addEventListener("input",()=>{
 inputRevision++;
 count.textContent=textarea.value.length+"/5000";
 resultEmpty.hidden=false;
 resultContent.hidden=true;
});
document.querySelectorAll("[data-sample]").forEach(button=>button.addEventListener("click",()=>{
 textarea.value=examples[button.dataset.sample]||"";
 textarea.dispatchEvent(new Event("input"));
 textarea.focus();
}));
menuToggle.addEventListener("click",()=>{
 const open=nav.classList.toggle("open");
 menuToggle.setAttribute("aria-expanded",String(open));
});
nav.querySelectorAll("a").forEach(link=>link.addEventListener("click",()=>{
 nav.classList.remove("open");
 menuToggle.setAttribute("aria-expanded","false");
}));
async function readBoundedModel(response){
 if(!response.ok || !response.body)throw new Error("Browser model download failed.");
 const length=response.headers.get("content-length");
 if(length!==null && Number(length)>MAX_MODEL_BYTES){
  await response.body.cancel();
  throw new Error("Browser model is bigger than the delivery limit.");
 }
 const reader=response.body.getReader();
 const decoder=new TextDecoder("utf-8",{fatal:true});
 let bytes=0;
 let json="";
 try {
  while(true){
   const {done,value}=await reader.read();
   if(done)break;
   bytes+=value.byteLength;
   if(bytes>MAX_MODEL_BYTES)throw new Error("Browser model is bigger than the delivery limit.");
   json+=decoder.decode(value,{stream:true});
  }
  return JSON.parse(json+decoder.decode());
 } finally {
  await reader.cancel().catch(()=>{});
  reader.releaseLock();
 }
}
function loadBrowserModel(){
 if(!browserModelPromise){
  const integrity=window.NEWS_MODEL_INTEGRITY;
  if(!/^sha256-[A-Za-z0-9+/]{43}=$/.test(integrity||""))return Promise.reject(new Error("Browser model integrity metadata is missing."));
  browserModelPromise=fetch(MODEL_URL,{
   method:"GET",mode:"same-origin",credentials:"omit",redirect:"error",
   referrerPolicy:"no-referrer",integrity,signal:AbortSignal.timeout(12000)
  }).then(readBoundedModel).then(model=>{
   if(model.format_version!==1||model.model_type!=="tfidf_logistic_regression")throw new Error("Unsupported browser model format.");
   const {vocabulary,idf,coefficient,intercept,ngram_range,stop_words}=model;
   if(!vocabulary || typeof vocabulary!=="object" || !Array.isArray(idf) || !Array.isArray(coefficient) ||
      !idf.length || idf.length!==coefficient.length || !idf.every(Number.isFinite) ||
      !coefficient.every(Number.isFinite) || !Number.isFinite(intercept) ||
      !Object.values(vocabulary).every(i=>Number.isSafeInteger(i)&&i>=0&&i<idf.length) ||
      !Array.isArray(ngram_range) || ngram_range.length!==2 ||
      !ngram_range.every(v=>Number.isSafeInteger(v)&&v>=1&&v<=3) || ngram_range[1]<ngram_range[0] ||
      (stop_words!==undefined&&(!Array.isArray(stop_words)||!stop_words.every(w=>typeof w==="string")))){
    throw new Error("Browser model did not pass shape validation.");
   }
   return model;
  }).catch(error=>{browserModelPromise=null;throw error;});
 }
 return browserModelPromise;
}
function predictInBrowser(text,model){
 const counts=new Map();
 // Match sklearn's default (?u)\\b\\w\\w+\\b token pattern more closely.
 const tokenPattern=/[\p{L}\p{N}_]{2,}/gu;
 const stopWords=new Set(model.stop_words||[]);
 const normalized=model.lowercase===false?text:text.toLowerCase();
 const tokens=(normalized.match(tokenPattern)||[]).filter(token=>!stopWords.has(token));
 const minN=(model.ngram_range||[1,1])[0];
 const maxN=(model.ngram_range||[1,1])[1];
 for(let n=minN;n<=maxN;n++){
  for(let i=0;i<=tokens.length-n;i++){
   const term=tokens.slice(i,i+n).join(" ");
   counts.set(term,(counts.get(term)||0)+1);
  }
 }
 const features=new Map();
 for(const [term,termCount] of counts){
  const index=model.vocabulary[term];
  if(!Object.hasOwn(model.vocabulary,term))continue;
  const tf=model.sublinear_tf?1+Math.log(termCount):termCount;
  features.set(index,tf*model.idf[index]);
 }
 if(model.norm==="l2"){
  let squared=0;
  for(const value of features.values())squared+=value*value;
  const norm=Math.sqrt(squared);
  if(norm>0)for(const [index,value] of features)features.set(index,value/norm);
 }
 let score=model.intercept;
 for(const [index,value] of features)score+=value*model.coefficient[index];
 const fakeProbability=score>=0?1/(1+Math.exp(-score)):Math.exp(score)/(1+Math.exp(score));
 const prediction=score>0?"FAKE":"REAL";
 return {prediction,confidence:Math.max(fakeProbability,1-fakeProbability),fakeProbability,realProbability:1-fakeProbability,matchedTerms:features.size};
}
function showResult(label, explanation, isError=false, confidence=null){
 resultEmpty.hidden=true;
 resultContent.hidden=false;
 document.querySelector("#result-label").textContent=label;
 const explanationNode=document.querySelector("#result-explanation");
 explanationNode.textContent=explanation;
 resultContent.querySelector(".result-badge").classList.toggle("error",isError);
 resultContent.querySelector(".result-disclaimer").textContent="Browser-side machine-learning classification only — not independent fact verification.";
 let confidenceNode=document.querySelector("#result-confidence");
 if(!confidenceNode){
  confidenceNode=document.createElement("p");
  confidenceNode.id="result-confidence";
  confidenceNode.className="result-confidence";
  explanationNode.insertAdjacentElement("afterend",confidenceNode);
 }
 confidenceNode.textContent=confidence===null?"":"Uncalibrated model score: "+confidence+"%";
 resultContent.scrollIntoView({behavior:"smooth",block:"nearest"});
}
const submitControl=form.querySelector('button[type="submit"]');
submitControl.disabled=false;
form.addEventListener("submit",async event=>{
 event.preventDefault();
 if(pending)return;
 const revision=inputRevision;
 const text=textarea.value.trim();
 if(!text){textarea.focus();return;}
 if(text.length>5000){showResult("Article too long","Please keep the article under 5,000 characters.",true);return;}
 pending=true;
 const submitButton=form.querySelector('button[type="submit"],button:not([type])');
 const originalText=submitButton?.textContent;
 if(submitButton){submitButton.disabled=true;submitButton.textContent="Analyzing…";}
 resultEmpty.hidden=true;
 resultContent.hidden=false;
 document.querySelector("#result-label").textContent="Loading model…";
 document.querySelector("#result-explanation").textContent="Loading the trained model into your browser. Article text stays on this device.";
 document.querySelector("#result-confidence")?.replaceChildren();
 resultContent.querySelector(".result-badge").classList.toggle("error",false);
 try{
  const model=await loadBrowserModel();
  if(inputRevision!==revision || textarea.value.trim()!==text)return;
  const result=predictInBrowser(text,model);
  const review=window.NewsReviewPolicy.review(result);
  showResult(review.label,review.reason,false,review.score);
 }catch(error){
  if(inputRevision!==revision || textarea.value.trim()!==text)return;
  showResult("Model unavailable","The local model could not be verified or loaded. Retry over HTTPS or localhost; your article was not uploaded.",true);
 }finally{
  pending=false;
  if(submitButton){submitButton.disabled=false;submitButton.textContent=originalText||"Check Article";}
 }
});
