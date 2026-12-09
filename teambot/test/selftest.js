// End-to-end self-test: fake Telegram + fake GitHub API + fake Claude + real git repos.
// Run: node teambot/test/selftest.js
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const http = require('http');
const { execFileSync } = require('child_process');
const { TeamBot } = require('../teambot.js');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TOKEN = '123:TEST';
const GROUP = -1001;
const OWNER = { id: 1, first_name: 'Owner', is_bot: false };
const FRIEND = { id: 2, first_name: 'Friend', is_bot: false };
const BOT = { id: 999, is_bot: true, first_name: 'Claude 2', username: 'TestTeamBot' };

let passed = 0;
let failed = 0;
function check(name, cond, extra) {
  if (cond) { passed++; console.log('  ok   ' + name); } else { failed++; console.log('  FAIL ' + name + (extra ? '\n       ' + extra : '')); }
}

// ---------- fake servers ----------
const tg = { updates: [], sent: [], nextUpdate: 1, nextMsg: 100, docs: [] };
const gh = { branches: { main: 'aaa1111' }, compare: {} };

function json(res, obj) { res.setHeader('content-type', 'application/json'); res.end(JSON.stringify(obj)); }

const server = http.createServer((req, res) => {
  let body = [];
  req.on('data', (d) => body.push(d));
  req.on('end', async () => {
    body = Buffer.concat(body);
    const url = new URL(req.url, 'http://x');
    if (url.pathname.startsWith('/repos/o/r/')) return fakeGithub(url, res);
    if (url.pathname.startsWith(`/file/bot${TOKEN}/`)) { res.end(Buffer.from('FAKEJPEG')); return; }
    const m = url.pathname.match(/^\/bot([^/]+)\/(\w+)$/);
    if (!m || m[1] !== TOKEN) return json(res, { ok: false, error_code: 401, description: 'Unauthorized' });
    const method = m[2];
    let p = {};
    if ((req.headers['content-type'] || '').includes('application/json')) p = JSON.parse(body.toString() || '{}');
    switch (method) {
      case 'getMe': return json(res, { ok: true, result: BOT });
      case 'deleteWebhook':
      case 'setMyCommands': return json(res, { ok: true, result: true });
      case 'getUpdates': {
        const until = Date.now() + 800;
        while (Date.now() < until) {
          const ready = tg.updates.filter((u) => u.update_id >= (p.offset || 0));
          if (ready.length) return json(res, { ok: true, result: ready });
          await sleep(30);
        }
        return json(res, { ok: true, result: [] });
      }
      case 'sendMessage': {
        if (tg.migrated && tg.migrated[p.chat_id]) {
          return json(res, { ok: false, error_code: 400, description: 'Bad Request: group chat was upgraded to a supergroup chat', parameters: { migrate_to_chat_id: tg.migrated[p.chat_id] } });
        }
        const msg = { message_id: tg.nextMsg++, chat: { id: p.chat_id }, from: BOT, text: p.text, reply_to: p.reply_parameters && p.reply_parameters.message_id };
        tg.sent.push({ method, ...msg });
        return json(res, { ok: true, result: msg });
      }
      case 'editMessageText':
        tg.sent.push({ method, message_id: p.message_id, text: p.text });
        return json(res, { ok: true, result: true });
      case 'sendDocument': {
        const msg = { message_id: tg.nextMsg++, chat: { id: GROUP }, from: BOT };
        tg.docs.push(body.toString('utf8'));
        tg.sent.push({ method, ...msg, text: '[document]' });
        return json(res, { ok: true, result: msg });
      }
      case 'getFile': return json(res, { ok: true, result: { file_id: p.file_id, file_path: 'photos/p1.jpg' } });
      default: return json(res, { ok: false, error_code: 400, description: 'unknown method ' + method });
    }
  });
});

function fakeGithub(url, res) {
  const p = url.pathname.replace('/repos/o/r', '');
  const commit = (sha, msg) => ({ sha, commit: { message: msg, author: { name: 'N64Mario', date: new Date().toISOString() } } });
  if (p === '/branches') return json(res, Object.entries(gh.branches).map(([name, sha]) => ({ name, commit: { sha } })));
  let m = p.match(/^\/compare\/(\w+)\.\.\.(\w+)$/);
  if (m) return json(res, { commits: [commit(m[2], 'Second change'), commit(m[2] + 'x', 'Third change')] });
  if (p === '/commits') return json(res, [commit('ccc', 'First commit on new branch')]);
  m = p.match(/^\/commits\/(\w+)$/);
  if (m) return json(res, commit(m[1], 'Latest change'));
  res.statusCode = 404;
  return json(res, { message: 'Not Found' });
}

// ---------- helpers ----------
let fakeMsgId = 1;
function push(message) {
  const msg = { message_id: fakeMsgId++, date: Math.floor(Date.now() / 1000), chat: { id: GROUP, type: 'supergroup' }, ...message };
  tg.updates.push({ update_id: tg.nextUpdate++, message: msg });
  return msg;
}
function say(from, text, extra = {}) { return push({ from, text, ...extra }); }

async function waitFor(pred, ms = 8000, label = '') {
  const until = Date.now() + ms;
  while (Date.now() < until) {
    const hit = tg.sent.find(pred);
    if (hit) return hit;
    await sleep(40);
  }
  return null;
}
function sentAfter(n) { return tg.sent.slice(n); }
async function waitText(re, since, ms) { return waitFor((s, i) => tg.sent.indexOf(s) >= since && re.test(s.text || ''), ms); }

function permissionPath(dir) {
  const p = path.resolve(dir).replace(/\\/g, '/');
  const m = p.match(/^([A-Za-z]):\/?(.*)$/);
  return (m ? `//${m[1].toLowerCase()}/${m[2]}` : '/' + p).replace(/\/+$/, '') + '/**';
}

function git(cwd, ...args) { return execFileSync('git', args, { cwd, encoding: 'utf8' }).trim(); }

async function main() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'teambot-test-'));
  const remote = path.join(tmp, 'remote.git');
  const work = path.join(tmp, 'work');
  const botDir = path.join(tmp, 'bot');
  fs.mkdirSync(botDir);
  git(tmp, 'init', '-q', '--bare', '-b', 'main', remote);
  git(tmp, 'init', '-q', '-b', 'main', work);
  git(work, 'config', 'user.name', 'Test');
  git(work, 'config', 'user.email', 'test@example.com');
  fs.writeFileSync(path.join(work, 'README.md'), 'test\n');
  git(work, 'add', '.');
  git(work, 'commit', '-q', '-m', 'init');
  git(work, 'remote', 'add', 'origin', remote);
  git(work, 'push', '-q', '-u', 'origin', 'main');

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const claudeLog = path.join(tmp, 'claude-calls.jsonl');
  process.env.FAKE_CLAUDE_LOG = claudeLog;
  const calls = () => (fs.existsSync(claudeLog) ? fs.readFileSync(claudeLog, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);

  const cfgPath = path.join(botDir, 'config.json');
  fs.writeFileSync(cfgPath, JSON.stringify({
    bot_token: TOKEN,
    claude_name: 'Claude 2',
    repo_path: work,
    work_branch: 'claude2',
    claude_command: `node "${path.join(__dirname, 'fake-claude.js')}"`,
    telegram_api: base,
    github_api: base,
    progress_seconds: 4,
    share_usage: true,
    redact: ['SecretOwnerName', 'secretowner@example.com'],
    github_watch: { enabled: false, repo: 'o/r' },
  }, null, 2));

  const bot = new TeamBot(cfgPath, { quiet: true });
  bot.start().catch((e) => { console.error('bot crashed', e); failed++; });
  await sleep(300);

  console.log('Pairing and permissions');
  let n = tg.sent.length;
  say(OWNER, '/task do something');
  check('refuses jobs before pairing', await waitText(/not connected/, n));
  n = tg.sent.length;
  say(OWNER, '/pair 000000');
  check('wrong pair code refused', await waitText(/Wrong code/, n));
  n = tg.sent.length;
  say(OWNER, `/pair ${bot.pairCode}`);
  check('pairing works', await waitText(/Connected/, n));
  const savedCfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8'));
  check('pairing saved to config', savedCfg.group_chat_id === GROUP && savedCfg.owner_user_id === 1);

  n = tg.sent.length;
  const friendHello = say(FRIEND, '/task hi');
  check('unknown person refused', await waitText(/can't give me jobs/, n));
  n = tg.sent.length;
  say(FRIEND, 'hey bro how are you');
  await sleep(600);
  check('normal chat ignored', sentAfter(n).length === 0);
  n = tg.sent.length;
  say(OWNER, '/allow', { reply_to_message: friendHello });
  check('owner allows friend', await waitText(/Friend can now give me jobs/, n));
  n = tg.sent.length;
  say(FRIEND, '/deny', { reply_to_message: say(OWNER, 'hi') });
  check('only owner can /allow or /deny', await waitText(/Only the owner/, n));
  n = tg.sent.length;
  say(FRIEND, '/task@SomeOtherBot hi');
  await sleep(600);
  check('commands for other bots ignored', sentAfter(n).length === 0);

  console.log('Task with commit + push');
  n = tg.sent.length;
  const t1 = say(FRIEND, '/task COMMIT please add a hello file');
  const done1 = await waitText(/#\d+ done/, n, 20000);
  check('task finished', !!done1, JSON.stringify(sentAfter(n).map((s) => s.text)));
  check('final message has the answer', done1 && /Done: I did the job/.test(done1.text));
  check('final message lists the commit', done1 && /claude2: 1 new commit/.test(done1.text) && /Add hello file/.test(done1.text), done1 && done1.text);
  check('final message says pushed', done1 && /Pushed to GitHub \(claude2\)/.test(done1.text), done1 && done1.text);
  check('final message replies to the task message', done1 && done1.reply_to === t1.message_id);
  check('branch really on the remote', git(remote, 'log', '--format=%s', '-1', 'claude2') === 'Add hello file');
  check('progress message was edited with steps', !!(await waitFor((s) => s.method === 'editMessageText' && /done after/.test(s.text), 3000)));
  check('heads-up about usage sent', !!(await waitFor((s) => /Heads up: Claude 2's Claude plan has used 80% of its weekly limit/.test(s.text || ''), 2000)));
  const c1 = calls()[0];
  check('claude got the task text and branch rule', c1 && /please add a hello file/.test(c1.prompt) && /branch "claude2"/.test(c1.prompt));
  check('claude ran with task settings', c1 && c1.args.includes('acceptEdits') && c1.args.some((a) => /settings-task\.json/.test(a)));
  check('claude ran inside the repo', c1 && path.resolve(c1.cwd) === path.resolve(work));
  check('claude isolated: no connectors, browser, user settings, skills', c1 && ['--strict-mcp-config', '--no-chrome', '--disable-slash-commands'].every((f) => c1.args.includes(f)) && c1.args.includes('project,local'));
  check('claude told the privacy rules', c1 && /Privacy \(strict\)/.test(c1.prompt) && /Never reveal anything about the people behind this PC/.test(c1.prompt));
  const settings = JSON.parse(fs.readFileSync(bot.settingsTask, 'utf8'));
  const scoped = permissionPath(work);
  check('file access limited to the project folder', settings.permissions.allow.includes(`Read(${scoped})`) && settings.permissions.allow.includes(`Edit(${scoped})`) && !settings.permissions.allow.includes('Read'), JSON.stringify(settings.permissions.allow.slice(0, 4)));
  check('hooks and memory off', settings.disableAllHooks === true && settings.autoMemoryEnabled === false);
  check('looking outside the repo with git/python is blocked', ['Bash(git -C *)', 'Bash(python -c*)', 'Bash(git config --global*)'].every((r) => settings.permissions.deny.includes(r)));

  console.log('Follow-up by replying');
  n = tg.sent.length;
  say(OWNER, 'COMMIT also add a second line', { reply_to_message: { message_id: done1.message_id, from: BOT, text: done1.text } });
  const done2 = await waitText(/#\d+ done/, n, 20000);
  check('follow-up finished', !!done2);
  const c2 = calls()[1];
  const sid1 = c1 && JSON.parse(fs.readFileSync(bot.statePath, 'utf8')).tasks[1].session_id;
  check('follow-up resumed the same Claude session', c2 && c2.args.includes('--resume') && c2.args.includes(sid1), c2 && c2.args.join(' '));
  check('follow-up prompt says follow-up', c2 && /Follow-up from Owner/.test(c2.prompt));

  console.log('Mention + question');
  n = tg.sent.length;
  say(FRIEND, '@TestTeamBot what branch are you on?');
  check('mention starts a task', !!(await waitText(/#\d+ done/, n, 20000)));
  n = tg.sent.length;
  say(OWNER, '/ask how does it work?');
  const done4 = await waitText(/#\d+ done/, n, 20000);
  check('question answered', !!done4);
  const c4 = calls()[calls().length - 1];
  check('question runs read-only', c4 && c4.args.some((a) => /settings-ask\.json/.test(a)) && c4.args.includes('default') && /do not create, change or delete files/.test(c4.prompt));
  check('question does not push', done4 && !/Pushed/.test(done4.text));

  console.log('Queue, status, cancel, stop');
  n = tg.sent.length;
  say(OWNER, '/task SLOW long job');
  await waitText(/#\d+ · starting/, n, 5000);
  await sleep(1500);
  say(FRIEND, '/task second job');
  const queued = await waitText(/in the queue \(position 1\)/, n);
  check('second task queued', !!queued);
  const qid = queued && Number(queued.text.match(/#(\d+)/)[1]);
  say(OWNER, '/status');
  check('/status shows the running job', !!(await waitText(/working .*\n“SLOW long job”/, n)));
  say(OWNER, '/queue');
  check('/queue lists both', !!(await waitText(/▶️ #\d+ .*\n⏳ #\d+ from Friend/, n)));
  say(OWNER, `/cancel ${qid}`);
  check('/cancel removes waiting job', !!(await waitText(/Removed #/, n)));
  say(OWNER, '/stop');
  check('/stop stops the job', !!(await waitText(/stopped by Owner/, n, 10000)));
  await sleep(1200);
  check('cancelled job never ran', !calls().some((c) => /second job/.test(c.prompt)));

  console.log('Failures, long answers, blocked tools, usage');
  n = tg.sent.length;
  say(OWNER, '/task FAIL this one');
  const f = await waitText(/failed after/, n, 20000);
  check('failure reported', f && /Something broke on purpose/.test(f.text), f && f.text);
  n = tg.sent.length;
  say(OWNER, '/task LONG answer please');
  await waitText(/#\d+ done/, n, 20000);
  check('long answer sent as a file', !!(await waitFor((s, i) => i >= n && s.method === 'sendDocument', 3000)) && tg.docs.some((d) => /very long answer/.test(d)));
  n = tg.sent.length;
  say(OWNER, '/task DENY clean up');
  check('blocked tools reported', !!(await waitText(/blocked by my safety list, so I used another way: 💻 rm -rf build/, n, 20000)));
  n = tg.sent.length;
  say(OWNER, '/usage');
  check('/usage shows plan use', !!(await waitText(/Weekly limit: 80% used/, n)));

  bot.cfg.share_usage = false;
  n = tg.sent.length;
  say(OWNER, '/usage');
  check('/usage hidden when share_usage is off', !!(await waitText(/plan details are private/, n)));
  bot.cfg.share_usage = true;

  console.log('Privacy filter');
  n = tg.sent.length;
  say(OWNER, '/task LEAK who are you');
  const leak = await waitText(/#\d+ done/, n, 20000);
  const allText = sentAfter(n).map((s) => s.text || '').join('\n');
  check('owner name hidden', leak && /My owner is \[hidden\]/.test(leak.text), leak && leak.text);
  check('owner email hidden', leak && !/secretowner@example\.com/.test(allText));
  check('home folder hidden', !allText.toLowerCase().includes(os.homedir().toLowerCase()) && !allText.toLowerCase().includes(os.homedir().replace(/\\/g, '/').toLowerCase()), allText);

  console.log('Lost session falls back to a fresh one');
  const st = bot.state;
  st.tasks[1].session_id = 'gone-session';
  n = tg.sent.length;
  say(OWNER, 'COMMIT continue please', { reply_to_message: { message_id: done1.message_id, from: BOT, text: done1.text } });
  const done5 = await waitText(/#\d+ done/, n, 20000);
  check('fresh session after lost one', !!done5);
  const last = calls()[calls().length - 1];
  check('fresh run has earlier task context', last && !last.args.includes('--resume') && /continues earlier task #1/.test(last.prompt));

  console.log('Photo attachment');
  n = tg.sent.length;
  push({ from: OWNER, caption: '/task look at this screenshot', photo: [{ file_id: 'small' }, { file_id: 'big' }] });
  await waitText(/#\d+ done/, n, 20000);
  const pc = calls()[calls().length - 1];
  check('photo saved and given to Claude', pc && /Attached files/.test(pc.prompt) && /photo-\d+\.jpg/.test(pc.prompt));
  const photoPath = pc && pc.prompt.match(/- (.*photo-\d+\.jpg)/);
  check('photo file exists', photoPath && fs.readFileSync(photoPath[1], 'utf8') === 'FAKEJPEG');

  console.log('Video attachment');
  n = tg.sent.length;
  push({ from: OWNER, caption: '/task use this clip', video: { file_id: 'vid', file_size: 1000 } });
  await waitText(/#\d+ done/, n, 20000);
  const vc = calls()[calls().length - 1];
  check('video saved and given to Claude', vc && /Attached files/.test(vc.prompt) && /video-\d+\.mp4/.test(vc.prompt));
  n = tg.sent.length;
  push({ from: OWNER, caption: '/task big clip', video: { file_id: 'big', file_size: 50 * 1024 * 1024 } });
  await waitText(/#\d+ done/, n, 20000);
  const bc = calls()[calls().length - 1];
  check('too-big video reported to Claude', bc && /bigger than 20 MB/.test(bc.prompt));

  console.log('GitHub watch');
  bot.cfg.github_watch = { enabled: true, repo: 'o/r', token: '' };
  await bot.githubTick();
  n = tg.sent.length;
  await bot.githubTick();
  check('no message when nothing changed', sentAfter(n).length === 0);
  gh.branches.main = 'bbb2222';
  gh.branches.feature = 'ccc3333';
  await bot.githubTick();
  check('new commits announced', !!(await waitText(/new commits on main:\n• Second change \(N64Mario\)/, n)));
  check('new branch announced', !!(await waitText(/New branch on GitHub: feature/, n)));

  console.log('Group upgrade + restart');
  push({ from: OWNER, migrate_to_chat_id: -100777 });
  await sleep(800);
  check('group id follows supergroup upgrade', JSON.parse(fs.readFileSync(cfgPath, 'utf8')).group_chat_id === -100777);
  tg.migrated = { [-100777]: -100888 };
  n = tg.sent.length;
  await bot.sendGroup('after upgrade', 5).catch((e) => console.log('       ' + e.message));
  check('message still delivered when Telegram reports an upgrade on send', !!(await waitFor((s, i) => i >= n && s.chat.id === -100888 && s.text === 'after upgrade', 2000)));
  check('new group id saved after send-time upgrade', JSON.parse(fs.readFileSync(cfgPath, 'utf8')).group_chat_id === -100888);

  bot.stopping = true;
  await sleep(1200);
  fs.unlinkSync(bot.lockPath);
  const state = JSON.parse(fs.readFileSync(bot.statePath, 'utf8'));
  state.current = 2;
  state.tasks[2].status = 'running';
  fs.writeFileSync(bot.statePath, JSON.stringify(state));
  n = tg.sent.length;
  const bot2 = new TeamBot(cfgPath, { quiet: true });
  bot2.start().catch((e) => { console.error('bot2 crashed', e); failed++; });
  check('restart reports interrupted task', !!(await waitText(/Task #2 was interrupted/, n)));
  check('restart says online', !!(await waitText(/is online/, n)));
  bot2.stopping = true;

  console.log(`\n${passed} passed, ${failed} failed`);
  await sleep(1200);
  server.close();
  try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (_) { /* ignore */ }
  process.exit(failed ? 1 : 0);
}

main().catch((e) => { console.error(e); process.exit(1); });
