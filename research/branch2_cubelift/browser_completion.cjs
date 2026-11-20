/* B2 adapter: accept a short editorial heading before the exact response markers.
 * Preserve the complete visible answer and all existing bounded event waiting.
 */
const base = require('../../tools/web-review/completion_signal.cjs');

function selectB2Review(texts, taskId, generating) {
  if (generating || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$/.test(taskId)) return null;
  const begin = `BEGIN_WEB_REVIEW:${taskId}`, end = `END_WEB_REVIEW:${taskId}`;
  for (let i = texts.length - 1; i >= 0; i--) {
    const text = texts[i].trim(), at = text.indexOf(begin);
    if (at < 0 || at > 300) continue;
    const prefix = text.slice(0, at).trim();
    if (prefix.split('\n').filter(x => x.trim()).length > 2 || /Task ID:|Task type:|Question:|Return .*format:/i.test(prefix)) continue;
    if (text.includes('Return professional English in this format:')) continue;
    if (text.split(begin).length !== 2 || text.split(end).length !== 2 || text.indexOf(end) <= at) continue;
    const markers = [...text.matchAll(/(?:BEGIN|END)_WEB_REVIEW:([^\s]+)/g)].map(m => m[1]);
    if (markers.length === 2 && markers.every(id => id === taskId)) return {index: i, text};
  }
  return null;
}

function adaptPage(page) {
  return {evaluate(expression, arg) {
    const original = base.selectCompletedReview.toString();
    if (typeof expression !== 'string' || expression.split(original).length !== 2) throw new Error('Unexpected completion expression; inspect upstream before adapting');
    return page.evaluate(expression.replace(original, selectB2Review.toString()), arg);
  }};
}

module.exports = {selectB2Review, adaptPage,
  startReviewWatch: (page, id, options) => base.startReviewWatch(adaptPage(page), id, options),
  waitForWatchResult: base.waitForWatchResult};
