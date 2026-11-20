const assert = require('node:assert/strict');
const {selectCompletedReview, waitForReviewCompletion, waitForCompletedReview, startReviewWatch, waitForWatchResult} = require('./completion_signal.cjs');
const id = 'task_v4';
const answer = `BEGIN_WEB_REVIEW:${id}\nComplete answer.\nEND_WEB_REVIEW:${id}`;
assert.equal(selectCompletedReview([answer], id, true), null, 'END while still generating is insufficient');
assert.equal(selectCompletedReview([`Return professional English in this format:\n${answer}`], id, false), null, 'prompt template is not a response');
assert.equal(selectCompletedReview([answer.replaceAll(id, 'other')], id, false), null, 'another task is not this task');
assert.equal(selectCompletedReview([answer.replace(`END_WEB_REVIEW:${id}`, '')], id, false), null, 'truncated answer is incomplete');
assert.equal(selectCompletedReview([answer + `\nEND_WEB_REVIEW:${id}`], id, false), null, 'duplicate markers are ambiguous');
assert.equal(selectCompletedReview([answer + '\nBEGIN_WEB_REVIEW:other'], id, false), null, 'mixed-task answer is rejected');
assert.deepEqual(selectCompletedReview(['Progress only.', answer], id, false), {index: 1, text: answer});
assert.throws(() => waitForReviewCompletion({taskId: id, timeoutMs: Infinity}), /Bounded timeout/);
async function lifecycleChecks() {
  const state = {generating: false, text: answer, callback: null, disconnected: false, rootsRead: 0, events: new Map()};
  global.location = {href: 'https://chatgpt.com/c/test'};
  global.window = {
    addEventListener(name, fn) {state.events.set(name, fn);},
    removeEventListener(name) {state.events.delete(name);}
  };
  global.document = {body: {}, querySelectorAll(selector) {
    if (selector === 'button[aria-label]') return state.generating ? [{getAttribute: () => '停止'}] : [];
    state.rootsRead++;
    return [{innerText: state.text, querySelectorAll: () => []}];
  }};
  global.MutationObserver = class {
    constructor(callback) {state.callback = callback;}
    observe() {}
    disconnect() {state.disconnected = true;}
  };
  let result = await waitForReviewCompletion({taskId: id, timeoutMs: 1000});
  assert.equal(result.trigger, 'initial_check');
  assert.ok(state.disconnected && state.events.size === 0, 'completed subscriptions release observer/listener');
  state.generating = true; state.disconnected = false; state.rootsRead = 0;
  const future = waitForReviewCompletion({taskId: id, timeoutMs: 1000});
  for (let i = 0; i < 10; i++) state.callback();
  assert.equal(state.rootsRead, 0, 'streaming mutations do not repeatedly read full answer/progress');
  state.generating = false; state.callback(); result = await future;
  assert.equal(result.trigger, 'dom_mutation');
  assert.equal(result.text, answer);
  state.text = answer.replaceAll(id, 'other');
  const navigation = waitForReviewCompletion({taskId: id, timeoutMs: 1000});
  state.events.get('pagehide')();
  assert.equal((await navigation).status, 'page_navigation', 'navigation is an error signal, not completion');
  result = await waitForReviewCompletion({taskId: id, timeoutMs: 1});
  assert.equal(result.status, 'watch_timeout', 'watchdog is an unresolved status, not a successful answer');
  let calls = 0;
  result = await waitForCompletedReview({evaluate: async () => (++calls < 3 ? {status: 'watch_timeout'} : {status: 'completed', text: answer})}, id, {intervalsMs: [1,1,1]});
  assert.equal(result.status, 'completed');assert.equal(calls, 3);
  result = await waitForCompletedReview({evaluate: async () => ({status: 'watch_timeout'})}, id, {intervalsMs: [1,1]});
  assert.equal(result.status, 'manual_check_required');assert.equal(result.automaticResend, false);
  calls = 0;
  result = await waitForCompletedReview({evaluate: async () => {calls++;throw new Error('context closed');}}, id, {intervalsMs: [1,1]});
  assert.equal(result.status, 'connection_or_page_error');assert.equal(calls, 1, 'broken page is not blindly retried');
  await assert.rejects(waitForCompletedReview({}, id, {intervalsMs: [Infinity]}), /Finite wait schedule/);
  let finish, writes = 0;calls = 0;
  const watch = startReviewWatch({evaluate: () => {calls++;return new Promise(resolve => {finish = resolve;});}}, id,
    {intervalsMs: [1000], onResult: async result => {assert.equal(result.text, answer);writes++;}});
  assert.equal(watch.status, 'pending', 'subscription immediately ACKs instead of occupying a long tool RPC');
  assert.equal((await waitForWatchResult(watch, 1)).status, 'pending');
  assert.equal((await waitForWatchResult(watch, 1)).status, 'pending');
  assert.equal(calls, 1, 'short host result waits do not recreate the DOM observer or read progress');
  finish({status: 'completed', text: answer, trigger: 'dom_mutation'});
  assert.equal((await waitForWatchResult(watch, 100)).status, 'settled');
  assert.equal(writes, 1, 'one durable callback survives earlier bounded host wait expiration');
  const failedDelivery = startReviewWatch({evaluate: async () => ({status: 'completed', text: answer})}, id,
    {intervalsMs: [1], onResult: async () => {throw new Error('archive unavailable');}});
  const failure = await waitForWatchResult(failedDelivery, 100);
  assert.equal(failure.status, 'delivery_error');
  assert.equal(failure.result.status, 'completed', 'archive failure cannot erase completed web result');
  assert.equal(failure.deliveryError, 'archive unavailable');
  await assert.rejects(waitForWatchResult(watch, 60001), /bounded to 60 seconds/);
  console.log('Completion signal: selector, lifecycle, schedule and immediate-ACK/durable-delivery checks PASS. Fixtures are not live browser evidence.');
}
lifecycleChecks().catch(error => {console.error(error);process.exitCode = 1;});
