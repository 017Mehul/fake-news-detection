const {test} = require("node:test");
const assert = require("node:assert/strict");
const {review} = require("../decision.js");
test("rejects borderline and out-of-vocabulary articles", () => {
  for (const data of [
    {prediction:"REAL", confidence:.69, matchedTerms:10},
    {prediction:"FAKE", confidence:.98, matchedTerms:0},
    {prediction:"FAKE", confidence:.98, matchedTerms:2},
    {prediction:"REAL", confidence:NaN, matchedTerms:10}
  ]) {
    assert.equal(review(data).label,"Inconclusive");
    assert.equal(review(data).score,null);
  }
});
test("clear scores are explicitly labeled as dataset similarity", () => {
  assert.match(review({prediction:"REAL",confidence:.7,matchedTerms:3}).label,/dataset.*real/);
  assert.match(review({prediction:"FAKE",confidence:.92,matchedTerms:7}).label,/dataset.*fake/);
  assert.equal(review({prediction:"FAKE",confidence:.92,matchedTerms:7}).score,"92.00");
});
test("exact shipped export loads with verified hash and abstains for unsupported text", async () => {
  const {loadExport} = require("../score-export.cjs");
  const {sha256, score} = await loadExport();
  assert.match(sha256,/^[a-f0-9]{64}$/);
  assert.equal(score(""),null);
  assert.equal(score("constructorzzzz zzyyxxx qqqqqzzzz"),null);
  assert.equal(score("a".repeat(5001)),null);
  assert.ok([0,1,null].includes(score("Official records published election results.")));
});
