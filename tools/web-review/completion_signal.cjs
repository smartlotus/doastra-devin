/* Read-only DOM completion detection for an already connected ChatGPT page.
 * Runs inside the page through public Playwright evaluate. No hidden API,
 * network request, permission click, message send, or periodic progress read.
 */
function selectCompletedReview(texts, taskId, generating) {
  if (generating || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$/.test(taskId)) return null;
  const begin = `BEGIN_WEB_REVIEW:${taskId}`;
  const end = `END_WEB_REVIEW:${taskId}`;
  for (let i = texts.length - 1; i >= 0; i--) {
    const text = texts[i].trim();
    // A prompt quoting the output template must not become a finished answer.
    if (!text.startsWith(begin) || text.includes('Return professional English in this format:')) continue;
    if (text.split(begin).length !== 2 || text.split(end).length !== 2) continue;
    if (text.indexOf(end) <= text.indexOf(begin)) continue;
    const markers = [...text.matchAll(/(?:BEGIN|END)_WEB_REVIEW:([^\s]+)/g)].map(m => m[1]);
    if (markers.length === 2 && markers.every(id => id === taskId)) return {index: i, text};
  }
  return null;
}

function waitForReviewCompletion(options) {
  const select = selectCompletedReview;
  const {taskId, timeoutMs, stopLabel = '停止'} = options;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0 || timeoutMs > 3600000) throw new Error('Bounded timeout required');
  return new Promise(resolve => {
    let observer, timer, settled = false;
    const finish = value => {
      if (settled) return;
      settled = true;
      observer?.disconnect();
      clearTimeout(timer);
      window.removeEventListener('pagehide', navigated);
      resolve({...value, taskId, observedUtc: new Date().toISOString(), url: location.href});
    };
    const navigated = () => finish({status: 'page_navigation'});
    const check = (trigger = 'dom_mutation') => {
      if ([...document.querySelectorAll('button[aria-label]')].some(e => e.getAttribute('aria-label') === stopLabel)) return;
      // These are visible response roots observed on the current UI, not private app state.
      const roots = [...document.querySelectorAll('[data-chatgpt-copy-reference][data-markdown-copy="contents"], [data-dil-message-id]')];
      const selected = select(roots.map(e => e.innerText), taskId, false);
      if (!selected) return;
      const root = roots[selected.index];
      const links = [...root.querySelectorAll('a[href]')].filter(e => /^https?:\/\//.test(e.href)).map(e => ({label: e.innerText, url: e.href}));
      finish({status: 'completed', trigger, text: selected.text, links});
    };
    observer = new MutationObserver(() => check('dom_mutation'));
    observer.observe(document.body, {childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['aria-label']});
    window.addEventListener('pagehide', navigated, {once: true});
    timer = setTimeout(() => finish({status: 'watch_timeout'}), timeoutMs);
    check('initial_check'); // Handles completion that occurred before subscription.
  });
}

function completionExpression(options) {
  // Public evaluate receives the same tested selector, with no captured Node closure.
  return `(() => {const selectCompletedReview = ${selectCompletedReview.toString()}; return (${waitForReviewCompletion.toString()})(${JSON.stringify(options)});})()`;
}

async function waitForCompletedReview(page, taskId, options = {}) {
  const intervalsMs = options.intervalsMs || [20 * 60000, 10 * 60000, 5 * 60000];
  if (!Array.isArray(intervalsMs) || !intervalsMs.length || intervalsMs.some(ms => !Number.isFinite(ms) || ms <= 0) || intervalsMs.reduce((a,b) => a+b, 0) > 3600000) throw new Error('Finite wait schedule capped at one hour required');
  const started = Date.now();
  for (let i = 0; i < intervalsMs.length; i++) {
    let result;
    try {
      result = await page.evaluate(completionExpression({taskId, timeoutMs: intervalsMs[i], stopLabel: options.stopLabel || '停止'}));
    } catch (error) {
      return {status: 'connection_or_page_error', error: error.message, taskId, elapsedMs: Date.now()-started, automaticResend: false};
    }
    if (result.status !== 'watch_timeout') return {...result, watchdogStage: i+1, elapsedMs: Date.now()-started};
    // Re-subscribe and run one initial check at the deadline, never read live progress.
  }
  return {status: 'manual_check_required', reason: 'watch_deadline_exhausted', taskId, elapsedMs: Date.now()-started, automaticResend: false};
}

function startReviewWatch(page, taskId, options = {}) {
  // Return an ACK immediately. A tool RPC can expire without cancelling this
  // retained job or the page observer; do not hold one RPC open for 35 minutes.
  const {onResult, ...waitOptions} = options;
  const watch = {taskId, status: 'pending', startedUtc: new Date().toISOString(), result: null, deliveryError: null};
  watch.promise = waitForCompletedReview(page, taskId, waitOptions).then(async result => {
    watch.result = result;
    watch.status = 'delivering';
    try {
      if (onResult) await onResult(result);
      watch.status = 'settled';
    } catch (error) {
      watch.deliveryError = String(error?.message || error);
      watch.status = 'delivery_error';
    }
    return watch;
  }).catch(error => {
    watch.result = {status: 'watch_error', taskId, error: String(error?.message || error), automaticResend: false};
    watch.status = 'settled';
    return watch;
  });
  return watch;
}

async function waitForWatchResult(watch, timeoutMs = 50000) {
  if (!Number.isFinite(timeoutMs) || timeoutMs < 0 || timeoutMs > 60000) throw new Error('Host result wait must be bounded to 60 seconds');
  let timer;
  try {
    await Promise.race([watch.promise, new Promise(resolve => {timer = setTimeout(resolve, timeoutMs);})]);
  } finally {
    clearTimeout(timer);
  }
  // Pending means the existing observer is still owned by watch, not a retry.
  return {taskId: watch.taskId, status: watch.status, result: watch.result, deliveryError: watch.deliveryError};
}

module.exports = {selectCompletedReview, waitForReviewCompletion, completionExpression, waitForCompletedReview, startReviewWatch, waitForWatchResult};
