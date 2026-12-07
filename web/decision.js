/* Browser review policy. Scores are not calibrated truth probabilities. */
(function (root) {
  const MIN_SCORE = 0.70;
  const MIN_MATCHED_TERMS = 3;
  function review(result) {
    if (!Number.isFinite(result.confidence) || !Number.isInteger(result.matchedTerms) || result.matchedTerms < MIN_MATCHED_TERMS ||
        result.confidence < MIN_SCORE) {
      return { label: "Inconclusive", score: null,
        reason: "The article did not contain enough familiar text patterns, or the model score was too close to call." };
    }
    return { label: result.prediction === "FAKE" ? "Closer to dataset’s fake class" : "Closer to dataset’s real class",
      score: (result.confidence * 100).toFixed(2),
      reason: "This compares the writing to labeled training examples. It does not establish whether any claim is true." };
  }
  const policy = { review, MIN_SCORE, MIN_MATCHED_TERMS };
  if (typeof module !== "undefined" && module.exports) module.exports = policy;
  else root.NewsReviewPolicy = policy;
})(globalThis);
