#!/usr/bin/env node
'use strict';
/*
 * TeamBot: a Telegram group bot that hands tasks to Claude Code on this PC.
 *
 *   /task fix the login bug   -> Claude Code works in the repo, live progress in the group,
 *                                final summary + commits pushed to the bot's own branch.
 *   reply to a bot message    -> follow-up in the same Claude session.
 *   normal chat               -> ignored, so people can talk freely.
 *
 * No dependencies: Node 18+ only. Setup guide: teambot/README.md
 */
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { spawn, execFile } = require('child_process');

const VERSION = '1.0.0';
const IS_WIN = process.platform === 'win32';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Telegram message fields that carry a downloadable file.
const MEDIA_KEYS = ['photo', 'document', 'video', 'animation', 'video_note', 'audio', 'voice'];

const DEFAULTS = {
  bot_token: '',
  claude_name: 'Claude',
  repo_path: '',
  work_branch: '',
  answer_plain_commands: true,
  auto_push: true,
  group_chat_id: null,
  owner_user_id: null,
  allowed_user_ids: [],
  claude_command: 'claude',
  model: '',
  permission_mode: 'acceptEdits',
  // privacy: Claude only sees the project folder; no connectors, browser, hooks, memory or personal
  // details; the PC owner's name/email/PC name are blanked out of everything sent to Telegram.
  privacy: true,
  share_usage: false,
  redact: [],
  // File tools (Read, Edit, Write, Glob, Grep) are added automatically, limited to repo_path.
  allowed_tools: [
    'TodoWrite', 'Task', 'WebSearch', 'WebFetch',
    'Bash(git *)', 'Bash(uv *)', 'Bash(python *)', 'Bash(py *)', 'Bash(pytest *)', 'Bash(ruff *)', 'Bash(mypy *)',
    'Bash(node *)', 'Bash(npm *)', 'Bash(npx *)',
  ],
  denied_tools: [
    'Bash(git push --force*)', 'Bash(git push -f*)', 'Bash(git push * --force*)', 'Bash(git push * -f*)',
    'Bash(git push origin main*)', 'Bash(git push origin master*)', 'Bash(git reset --hard*)',
    'Bash(git clean *)', 'Bash(rm -rf *)', 'Bash(git branch -D *)',
    // ways to look outside the project folder or at the owner's identity
    'Bash(git -C *)', 'Bash(git --git-dir*)', 'Bash(git --work-tree*)', 'Bash(git diff --no-index*)',
    'Bash(git config --global*)', 'Bash(git config --system*)', 'Bash(git config -l*)', 'Bash(git config --list*)',
    'Bash(python -c*)', 'Bash(py -c*)', 'Bash(uv run python -c*)', 'Bash(uv run -- python -c*)',
    'Bash(node -e*)', 'Bash(node --eval*)', 'Bash(node -p*)', 'Bash(node --print*)',
  ],
  max_task_minutes: 180,
  progress_seconds: 10,
  github_watch: { enabled: false, repo: '', every_minutes: 3, token: '' },
  telegram_api: 'https://api.telegram.org',
  github_api: 'https://api.github.com',
};

const READ_ONLY_TOOLS = [
  'TodoWrite', 'Task', 'WebSearch', 'WebFetch',
  'Bash(git status*)', 'Bash(git log*)', 'Bash(git diff*)', 'Bash(git show*)', 'Bash(git branch*)', 'Bash(git fetch*)',
];
const FILE_TOOLS = ['Read', 'Glob', 'Grep', 'Edit', 'Write', 'MultiEdit', 'NotebookEdit'];
const READ_FILE_TOOLS = ['Read', 'Glob', 'Grep'];

// Claude Code permission path for a folder and everything in it: D:\aimodel -> //d/aimodel/**
function permPath(dir) {
  let p = path.resolve(dir).replace(/\\/g, '/');
  const m = p.match(/^([A-Za-z]):\/?(.*)$/);
  if (m) p = `//${m[1].toLowerCase()}/${m[2]}`;
  else p = '/' + p;
  return p.replace(/\/+$/, '') + '/**';
}

// Personal details of the PC owner that must never reach Telegram.
function personalDetails(extra) {
  const os = require('os');
  const out = new Set();
  const add = (v) => { if (v && String(v).trim().length >= 3) out.add(String(v).trim()); };
  try {
    const a = JSON.parse(fs.readFileSync(path.join(os.homedir(), '.claude.json'), 'utf8')).oauthAccount || {};
    add(a.emailAddress); add(a.displayName); add(a.fullName);
    if (a.emailAddress) add(String(a.emailAddress).split('@')[0]);
  } catch (_) { /* not logged in that way */ }
  for (const k of ['user.name', 'user.email']) {
    try { add(require('child_process').execFileSync('git', ['config', '--global', k], { encoding: 'utf8', windowsHide: true }).trim()); } catch (_) { /* unset */ }
  }
  add(os.homedir());
  add(os.homedir().replace(/\\/g, '/'));
  add(os.homedir().replace(/^([A-Za-z]):/, (m, d) => '/' + d.toLowerCase()).replace(/\\/g, '/'));
  try { add(os.userInfo().username); } catch (_) { /* ignore */ }
  add(os.hostname());
  add(process.env.COMPUTERNAME);
  add(process.env.USERDOMAIN);
  for (const v of extra || []) add(v);
  return [...out].sort((a, b) => b.length - a.length);
}

const PRIVATE_ENV = ['COMPUTERNAME', 'USERDOMAIN', 'USERDOMAIN_ROAMINGPROFILE', 'LOGONSERVER', 'CLIENTNAME', 'USERNAME', 'SESSIONNAME'];

// ---------- small helpers ----------

function dur(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  if (d) return `${d}d ${h}h`;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${x}s`;
  return `${x}s`;
}

function clip(s, n) {
  s = String(s || '').replace(/\s+/g, ' ').trim();
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
}

function personName(u) {
  if (!u) return 'someone';
  return [u.first_name, u.last_name].filter(Boolean).join(' ') || u.username || String(u.id);
}

function shellQuote(a) {
  a = String(a);
  if (!/[\s"&|<>^()%!']/.test(a)) return a;
  return '"' + a.replace(/"/g, '\\"') + '"';
}

function safeName(s) {
  return String(s || 'file').replace(/[^A-Za-z0-9._-]+/g, '_').slice(-80) || 'file';
}

function writeJsonAtomic(file, data) {
  const tmp = file + '.tmp';
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2));
  fs.renameSync(tmp, file);
}

function runGit(cwd, args, timeoutMs = 120000) {
  return new Promise((resolve, reject) => {
    execFile('git', args, { cwd, windowsHide: true, maxBuffer: 16 * 1024 * 1024, timeout: timeoutMs }, (err, stdout, stderr) => {
      if (err) {
        err.message = `git ${args[0]}: ${(stderr || err.message).trim().split('\n').slice(-3).join(' ')}`;
        reject(err);
      } else resolve(stdout);
    });
  });
}

function killTree(child) {
  if (!child || child.exitCode !== null) return;
  try {
    if (IS_WIN) execFile('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true }, () => {});
    else process.kill(-child.pid, 'SIGTERM');
  } catch (_) {
    try { child.kill('SIGKILL'); } catch (__) { /* already gone */ }
  }
}

function describeTool(block, repo) {
  const i = block.input || {};
  const rel = (p) => {
    if (!p) return '';
    const r = repo ? path.relative(repo, p) : p;
    return r && !r.startsWith('..') ? r.replace(/\\/g, '/') : String(p).replace(/\\/g, '/');
  };
  switch (block.name) {
    case 'Bash':
    case 'PowerShell': return '💻 ' + clip(i.description || i.command, 90);
    case 'Edit':
    case 'MultiEdit': return '✏️ Edit ' + rel(i.file_path);
    case 'Write': return '📝 Write ' + rel(i.file_path);
    case 'NotebookEdit': return '✏️ Edit ' + rel(i.notebook_path);
    case 'Read': return '📖 Read ' + rel(i.file_path);
    case 'Grep': return '🔎 Search "' + clip(i.pattern, 50) + '"';
    case 'Glob': return '🔎 Find ' + clip(i.pattern, 60);
    case 'WebSearch': return '🌐 Web search: ' + clip(i.query, 70);
    case 'WebFetch': return '🌐 Open ' + clip(i.url, 70);
    case 'Task':
    case 'Agent': return '🤖 Helper: ' + clip(i.description || i.prompt, 70);
    default: return '🔧 ' + block.name;
  }
}

// Telegram shows plain text here, so drop the markdown symbols that would show up raw.
function plainText(s) {
  return String(s || '')
    .replace(/```[a-zA-Z0-9]*\n?/g, '')
    .replace(/`([^`\n]+)`/g, '$1')
    .replace(/\*\*([^*\n]+)\*\*/g, '$1')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/^\s*[-*]\s+/gm, '• ')
    .trim();
}

function splitForTelegram(text, max = 3900) {
  const out = [];
  let rest = String(text || '');
  while (rest.length > max) {
    let cut = rest.lastIndexOf('\n', max);
    if (cut < max * 0.5) cut = max;
    out.push(rest.slice(0, cut));
    rest = rest.slice(cut).replace(/^\n/, '');
  }
  if (rest) out.push(rest);
  return out;
}

// ---------- Telegram ----------

class Telegram {
  constructor(token, apiBase) {
    this.base = `${apiBase}/bot${token}/`;
    this.fileBase = `${apiBase}/file/bot${token}/`;
  }

  async call(method, params = {}, { timeoutMs = 30000, form = null, retries = 3 } = {}) {
    for (let attempt = 0; ; attempt++) {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      let data;
      try {
        const res = await fetch(this.base + method, form
          ? { method: 'POST', body: form, signal: ctrl.signal }
          : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(params), signal: ctrl.signal });
        data = await res.json();
      } catch (e) {
        clearTimeout(timer);
        if (attempt >= retries) throw new Error(`${method}: network error (${e.name === 'AbortError' ? 'timeout' : e.message})`);
        await sleep(1000 * 2 ** attempt);
        continue;
      }
      clearTimeout(timer);
      if (data.ok) return data.result;
      if (data.error_code === 429 && attempt < 6) {
        await sleep(((data.parameters && data.parameters.retry_after) || 3) * 1000 + 300);
        continue;
      }
      const err = new Error(`${method}: ${data.description}`);
      err.code = data.error_code;
      err.description = data.description || '';
      err.migrateTo = data.parameters && data.parameters.migrate_to_chat_id;
      throw err;
    }
  }

  async download(filePath, dest) {
    const res = await fetch(this.fileBase + filePath);
    if (!res.ok) throw new Error(`download failed (${res.status})`);
    fs.writeFileSync(dest, Buffer.from(await res.arrayBuffer()));
  }
}

// ---------- the bot ----------

class TeamBot {
  constructor(configPath, { quiet = false } = {}) {
    this.configPath = path.resolve(configPath);
    this.dir = path.dirname(this.configPath);
    const base = path.basename(this.configPath, '.json');
    this.runtimeDir = path.join(this.dir, 'runtime', base === 'config' ? 'default' : base);
    fs.mkdirSync(this.runtimeDir, { recursive: true });
    this.statePath = path.join(this.runtimeDir, 'state.json');
    this.logPath = path.join(this.runtimeDir, 'teambot.log');
    this.lockPath = path.join(this.runtimeDir, 'teambot.lock');
    this.quiet = quiet;

    const raw = JSON.parse(fs.readFileSync(this.configPath, 'utf8'));
    this.cfg = { ...DEFAULTS, ...raw, github_watch: { ...DEFAULTS.github_watch, ...(raw.github_watch || {}) } };
    this.cfg.allowed_user_ids = (this.cfg.allowed_user_ids || []).map(Number);
    if (!this.cfg.bot_token || /PASTE/i.test(this.cfg.bot_token)) throw new Error('bot_token is empty in ' + this.configPath);
    if (!this.cfg.repo_path) throw new Error('repo_path is empty in ' + this.configPath);
    this.cfg.repo_path = path.resolve(this.dir, this.cfg.repo_path);
    if (!fs.existsSync(this.cfg.repo_path)) throw new Error('repo_path does not exist: ' + this.cfg.repo_path);

    this.state = { offset: 0, nextId: 1, queue: [], tasks: {}, msgToTask: {}, current: null, rate: null, gh: null, rateWarned: null };
    if (fs.existsSync(this.statePath)) {
      try { Object.assign(this.state, JSON.parse(fs.readFileSync(this.statePath, 'utf8'))); } catch (e) { this.log('state file unreadable, starting fresh: ' + e.message); }
    }
    this.tg = new Telegram(this.cfg.bot_token, this.cfg.telegram_api);
    this.redactList = this.cfg.privacy ? personalDetails(this.cfg.redact) : (this.cfg.redact || []).filter((v) => String(v).length >= 3);
    this.redactRes = this.redactList.map((v) => new RegExp(v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi'));
    this.running = null; // the live task
    this.live = null; // live progress of the running task
    this.stopping = false;
    this.pairCode = null;
    this.timers = [];
  }

  log(line) {
    const s = `[${new Date().toISOString()}] ${line}`;
    if (!this.quiet) console.log(s);
    try {
      if (fs.existsSync(this.logPath) && fs.statSync(this.logPath).size > 5 * 1024 * 1024) fs.renameSync(this.logPath, this.logPath + '.old');
      fs.appendFileSync(this.logPath, s + '\n');
    } catch (_) { /* logging must never crash the bot */ }
  }

  // Blank out the PC owner's personal details before anything goes to Telegram.
  clean(text) {
    let t = String(text == null ? '' : text);
    for (const re of this.redactRes) t = t.replace(re, '[hidden]');
    return t;
  }

  save() {
    const ids = Object.keys(this.state.tasks).map(Number).sort((a, b) => a - b);
    for (const id of ids.slice(0, Math.max(0, ids.length - 300))) delete this.state.tasks[id];
    const keys = Object.keys(this.state.msgToTask);
    if (keys.length > 3000) for (const k of keys.slice(0, keys.length - 3000)) delete this.state.msgToTask[k];
    writeJsonAtomic(this.statePath, this.state);
  }

  saveConfig() {
    const raw = JSON.parse(fs.readFileSync(this.configPath, 'utf8'));
    raw.group_chat_id = this.cfg.group_chat_id;
    raw.owner_user_id = this.cfg.owner_user_id;
    raw.allowed_user_ids = this.cfg.allowed_user_ids;
    writeJsonAtomic(this.configPath, raw);
  }

  // ---------- lifecycle ----------

  takeLock() {
    if (fs.existsSync(this.lockPath)) {
      const pid = Number(fs.readFileSync(this.lockPath, 'utf8'));
      let alive = false;
      try { if (pid && pid !== process.pid) { process.kill(pid, 0); alive = true; } } catch (_) { alive = false; }
      if (alive) throw new Error(`another copy of this bot is already running (process ${pid}). Close it first.`);
    }
    fs.writeFileSync(this.lockPath, String(process.pid));
  }

  async start() {
    this.takeLock();
    this.me = await this.tg.call('getMe').catch((e) => {
      if (e.code === 401 || e.code === 404) throw new Error('Telegram refused the bot_token. Copy it again from @BotFather into config.json.');
      throw e;
    });
    this.log(`TeamBot ${VERSION}: @${this.me.username} as "${this.cfg.claude_name}", repo ${this.cfg.repo_path}`);
    await this.tg.call('deleteWebhook', { drop_pending_updates: false }).catch(() => {});
    await this.tg.call('setMyCommands', {
      commands: [
        { command: 'task', description: 'Give Claude a job: /task fix the login bug' },
        { command: 'ask', description: 'Ask a question (no file changes)' },
        { command: 'status', description: 'What Claude is doing right now' },
        { command: 'queue', description: 'Tasks waiting' },
        { command: 'stop', description: 'Stop the current task' },
        { command: 'cancel', description: 'Remove a waiting task: /cancel 7' },
        { command: 'github', description: 'Latest pushes on GitHub' },
        { command: 'usage', description: 'Claude plan usage on this PC' },
        { command: 'help', description: 'How to use me' },
      ],
    }).catch((e) => this.log('setMyCommands failed: ' + e.message));
    this.writeSettingsFiles();

    if (!this.cfg.group_chat_id) {
      this.pairCode = String(crypto.randomInt(100000, 1000000));
      const lines = [
        '',
        '==============================================================',
        `  Add @${this.me.username} to your Telegram group, then send:`,
        '',
        `      /pair ${this.pairCode}`,
        '',
        '  in the group. The person who sends it becomes the owner.',
        '==============================================================',
        '',
      ];
      if (!this.quiet) console.log(lines.join('\n'));
      this.log('waiting for /pair ' + this.pairCode);
    }

    if (this.state.current) {
      const t = this.state.tasks[this.state.current];
      this.state.current = null;
      if (t && t.status === 'running') {
        t.status = 'interrupted';
        this.save();
        await this.sendGroup(`⚠️ Task #${t.id} was interrupted (the PC or the bot restarted).\nReply to this message to continue it.`, t.chatMsgId)
          .then((m) => m && this.linkMsg(m, t.id)).catch(() => {});
      }
    }
    if (this.cfg.group_chat_id) {
      const q = this.state.queue.length;
      await this.sendGroup(`🟢 ${this.cfg.claude_name} is online.${q ? ` ${q} task(s) waiting.` : ''} Send /help to see what I can do.`).catch((e) => this.log('online message failed: ' + e.message));
    }

    if (this.cfg.github_watch.enabled && this.cfg.github_watch.repo) {
      const every = Math.max(1, Number(this.cfg.github_watch.every_minutes) || 3) * 60000;
      this.githubTick();
      this.timers.push(setInterval(() => this.githubTick(), every));
    }
    this.pump();
    await this.pollLoop();
  }

  async shutdown(reason) {
    if (this.stopping) return;
    this.stopping = true;
    this.log('shutting down: ' + reason);
    for (const t of this.timers) clearInterval(t);
    if (this.live && this.live.child) {
      this.live.interrupted = true;
      killTree(this.live.child);
    }
    if (this.cfg.group_chat_id) {
      const msg = this.running
        ? `🔴 ${this.cfg.claude_name} went offline in the middle of task #${this.running.id}. Reply to its messages to continue later.`
        : `🔴 ${this.cfg.claude_name} went offline.`;
      await Promise.race([this.sendGroup(msg).catch(() => {}), sleep(4000)]);
    }
    if (this.running) {
      this.running.status = 'interrupted';
      this.state.current = null;
    }
    try { this.save(); } catch (_) { /* ignore */ }
    try { fs.unlinkSync(this.lockPath); } catch (_) { /* ignore */ }
  }

  async pollLoop() {
    let failures = 0;
    while (!this.stopping) {
      let updates;
      try {
        updates = await this.tg.call('getUpdates', {
          offset: this.state.offset,
          timeout: 50,
          allowed_updates: ['message', 'my_chat_member'],
        }, { timeoutMs: 65000, retries: 0 });
        failures = 0;
      } catch (e) {
        if (this.stopping) break;
        failures++;
        if (e.code === 409) this.log('Telegram says another program is using this bot token. Only run one copy per bot.');
        else this.log('getUpdates failed: ' + e.message);
        await sleep(Math.min(60000, 2000 * failures));
        continue;
      }
      for (const u of updates) {
        this.state.offset = u.update_id + 1;
        this.save();
        try {
          if (u.message) await this.handleMessage(u.message);
          else if (u.my_chat_member) await this.handleMembership(u.my_chat_member);
        } catch (e) {
          this.log('error handling update: ' + (e.stack || e.message));
        }
      }
    }
  }

  // ---------- sending ----------

  async send(chatId, text, replyTo) {
    const parts = splitForTelegram(this.clean(text));
    let first = null;
    for (let i = 0; i < parts.length; i++) {
      const params = { chat_id: chatId, text: parts[i], link_preview_options: { is_disabled: true } };
      if (replyTo && i === 0) params.reply_parameters = { message_id: replyTo, allow_sending_without_reply: true };
      let m;
      try {
        m = await this.tg.call('sendMessage', params);
      } catch (e) {
        // The group became a "supergroup" (happens when a bot is made admin): its ID changed.
        if (!e.migrateTo) throw e;
        if (chatId === this.cfg.group_chat_id) {
          this.cfg.group_chat_id = e.migrateTo;
          this.saveConfig();
          this.log('group upgraded to supergroup, new id ' + e.migrateTo);
        }
        chatId = e.migrateTo;
        params.chat_id = chatId;
        delete params.reply_parameters; // old message IDs don't exist in the new group
        m = await this.tg.call('sendMessage', params);
      }
      if (!first) first = m;
    }
    return first;
  }

  sendGroup(text, replyTo) {
    if (!this.cfg.group_chat_id) return Promise.resolve(null);
    return this.send(this.cfg.group_chat_id, text, replyTo);
  }

  reply(msg, text) {
    return this.send(msg.chat.id, text, msg.message_id);
  }

  async sendDocument(name, content, caption, replyTo) {
    const form = new FormData();
    form.append('chat_id', String(this.cfg.group_chat_id));
    if (caption) form.append('caption', this.clean(caption).slice(0, 1000));
    if (replyTo) form.append('reply_parameters', JSON.stringify({ message_id: replyTo, allow_sending_without_reply: true }));
    form.append('document', new Blob([this.clean(content)], { type: 'text/markdown' }), name);
    return this.tg.call('sendDocument', {}, { form });
  }

  linkMsg(m, taskId) {
    if (m && m.message_id) {
      this.state.msgToTask[m.message_id] = taskId;
      this.save();
    }
  }

  // ---------- incoming ----------

  isAllowed(userId) {
    return this.cfg.allowed_user_ids.includes(Number(userId)) || Number(userId) === Number(this.cfg.owner_user_id);
  }

  async handleMembership(upd) {
    const status = upd.new_chat_member && upd.new_chat_member.status;
    const chat = upd.chat;
    if (!['member', 'administrator'].includes(status) || chat.type === 'private') return;
    if (!this.cfg.group_chat_id) {
      await this.send(chat.id, `👋 Hi! I'm ${this.cfg.claude_name}.\nTo connect me to this group, send /pair followed by the code shown on the PC that runs me.`).catch(() => {});
    } else if (chat.id === this.cfg.group_chat_id && status === 'administrator') {
      await this.send(chat.id, '👍 Thanks, I can see the group properly now.').catch(() => {});
    }
  }

  async handleMessage(msg) {
    const chat = msg.chat;
    const from = msg.from || {};
    if (msg.migrate_to_chat_id && chat.id === this.cfg.group_chat_id) {
      this.cfg.group_chat_id = msg.migrate_to_chat_id;
      this.saveConfig();
      this.log('group upgraded to supergroup, new id ' + msg.migrate_to_chat_id);
      return;
    }
    if (from.is_bot) return;
    const raw = msg.text != null ? msg.text : (msg.caption || '');
    const myName = this.me.username;

    let cmd = null;
    let args = '';
    const cm = raw.match(/^\/([A-Za-z_]+)(?:@([A-Za-z0-9_]+))?(?:\s+([\s\S]*))?$/);
    if (cm) {
      if (cm[2] && cm[2].toLowerCase() !== myName.toLowerCase()) return; // meant for another bot
      cmd = cm[1].toLowerCase();
      args = (cm[3] || '').trim();
      const plainOk = !!cm[2] || this.cfg.answer_plain_commands || chat.type === 'private';
      if (!plainOk && cmd !== 'pair') return;
    }

    if (cmd === 'pair') return this.cmdPair(msg, args);
    if (cmd === 'id') return this.reply(msg, `${personName(from)}, your Telegram ID is ${from.id}\nThis chat's ID is ${chat.id}`);
    if (cmd === 'start' && chat.type === 'private') {
      return this.reply(msg, `Hi! I'm ${this.cfg.claude_name}. I work inside your team's Telegram group, not in private chat. Add me to the group and use /help there.`);
    }

    const mentionRe = new RegExp('@' + myName + '\\b', 'i');
    const repliedToMe = !!(msg.reply_to_message && msg.reply_to_message.from && msg.reply_to_message.from.id === this.me.id);
    const mentioned = !cmd && mentionRe.test(raw);
    if (!cmd && !repliedToMe && !mentioned) return; // people talking to each other

    if (!this.cfg.group_chat_id) {
      if (cmd) await this.reply(msg, 'I am not connected yet. Send /pair <code>; the code is shown on the PC that runs me.');
      return;
    }
    if (chat.id !== this.cfg.group_chat_id) {
      if (cmd && chat.type === 'private') await this.reply(msg, 'I only take orders inside the team group.');
      return;
    }
    if (!this.isAllowed(from.id)) {
      await this.reply(msg, `⛔ ${personName(from)}, you can't give me jobs yet.\nThe owner can reply to one of your messages with /allow.`);
      return;
    }

    if (cmd) return this.runCommand(cmd, args, msg);
    const text = raw.replace(mentionRe, '').trim();
    if (repliedToMe) {
      const parentId = this.state.msgToTask[msg.reply_to_message.message_id];
      return this.enqueue(msg, 'task', text, parentId);
    }
    return this.enqueue(msg, 'task', text, null);
  }

  async cmdPair(msg, code) {
    const from = msg.from || {};
    if (this.cfg.group_chat_id) {
      if (msg.chat.id === this.cfg.group_chat_id) return this.reply(msg, '✅ I am already connected to this group.');
      return; // stay silent in other chats
    }
    if (!this.pairCode || code !== this.pairCode) {
      return this.reply(msg, '❌ Wrong code. Look at the window on the PC that runs me and send /pair with the 6 digits shown there.');
    }
    if (msg.chat.type === 'private') return this.reply(msg, 'Send /pair inside the team group, not in private chat.');
    this.cfg.group_chat_id = msg.chat.id;
    this.cfg.owner_user_id = from.id;
    if (!this.cfg.allowed_user_ids.includes(from.id)) this.cfg.allowed_user_ids.push(from.id);
    this.saveConfig();
    this.pairCode = null;
    this.log(`paired with group ${msg.chat.id}, owner ${from.id}`);
    return this.reply(msg, [
      `✅ Connected! ${personName(from)} is my owner.`,
      '',
      'Next steps:',
      '1. Make me an admin of this group (Group info → Edit → Administrators → Add admin) so I can see replies and mentions.',
      `2. Your friend sends /id here, then you reply to their message with /allow so they can give me jobs too.`,
      '3. Try it: /task say hello and tell us what this project is',
      '',
      'Send /help any time.',
    ].join('\n'));
  }

  helpText() {
    const n = this.cfg.claude_name;
    const at = this.cfg.answer_plain_commands ? '' : `@${this.me.username}`;
    return [
      `🤖 ${n}: Claude Code on a teammate's PC.`,
      '',
      'Give jobs:',
      `/task${at} <what to do>: a job that can change the project (I commit + push to my branch)`,
      `/ask${at} <question>: a question only, I won't change files`,
      `@${this.me.username} <what to do>: same as /task`,
      'Reply to any of my messages: continue that same job (I remember it)',
      'Send a photo or file with /task in the caption: I can see it',
      '',
      'Control:',
      `/status${at}: what I'm doing now`,
      `/queue${at}: jobs waiting`,
      `/stop${at}: stop the current job`,
      `/cancel${at} <number>: remove a waiting job`,
      `/github${at}: latest pushes`,
      `/usage${at}: how much of the Claude plan is used on my PC`,
      '',
      'Owner only: reply to someone with /allow (or /deny), and /users to list who can give me jobs.',
      '',
      'Normal chat is ignored, so talk freely 🙂',
      `My branch: ${this.cfg.work_branch || '(whatever is checked out)'}`,
    ].join('\n');
  }

  async runCommand(cmd, args, msg) {
    switch (cmd) {
      case 'help':
      case 'start':
        return this.reply(msg, this.helpText());
      case 'task':
      case 'do':
        return this.enqueue(msg, 'task', args, this.parentFromReply(msg));
      case 'ask':
        return this.enqueue(msg, 'ask', args, this.parentFromReply(msg));
      case 'status':
        return this.reply(msg, this.statusText());
      case 'queue':
        return this.reply(msg, this.queueText());
      case 'stop':
        return this.cmdStop(msg);
      case 'cancel':
        return this.cmdCancel(msg, args);
      case 'usage':
        return this.reply(msg, this.usageText());
      case 'github':
        return this.cmdGithub(msg);
      case 'allow':
      case 'deny':
        return this.cmdAllow(msg, args, cmd === 'allow');
      case 'users':
        return this.reply(msg, 'People who can give me jobs:\n' + this.cfg.allowed_user_ids.map((id) => `• ${id}${id === this.cfg.owner_user_id ? ' (owner)' : ''}`).join('\n'));
      default:
        return this.reply(msg, `I don't know /${cmd}. Send /help.`);
    }
  }

  parentFromReply(msg) {
    const r = msg.reply_to_message;
    if (r && r.from && r.from.id === this.me.id) return this.state.msgToTask[r.message_id] || null;
    return null;
  }

  async cmdAllow(msg, args, allow) {
    if (Number(msg.from.id) !== Number(this.cfg.owner_user_id)) return this.reply(msg, 'Only the owner can do that.');
    let target = null;
    let label = '';
    const r = msg.reply_to_message;
    if (r && r.from && !r.from.is_bot) {
      target = r.from.id;
      label = personName(r.from);
    } else if (/^\d+$/.test(args)) {
      target = Number(args);
      label = args;
    }
    if (!target) return this.reply(msg, `Reply to a message from that person with /${allow ? 'allow' : 'deny'}, or send /${allow ? 'allow' : 'deny'} <their ID> (they get it with /id).`);
    if (allow) {
      if (!this.cfg.allowed_user_ids.includes(target)) this.cfg.allowed_user_ids.push(target);
      this.saveConfig();
      return this.reply(msg, `✅ ${label} can now give me jobs.`);
    }
    if (target === Number(this.cfg.owner_user_id)) return this.reply(msg, "The owner can't be removed.");
    this.cfg.allowed_user_ids = this.cfg.allowed_user_ids.filter((x) => x !== target);
    this.saveConfig();
    return this.reply(msg, `🚫 ${label} can no longer give me jobs.`);
  }

  async collectFiles(msg, taskId) {
    const sources = [msg];
    if (msg.reply_to_message) sources.push(msg.reply_to_message);
    const out = [];
    for (const m of sources) {
      let fileId = null;
      let name = null;
      if (m.photo && m.photo.length) {
        const p = m.photo[m.photo.length - 1];
        fileId = p.file_id;
        name = `photo-${m.message_id}.jpg`;
      } else {
        // Videos and voice/audio clips are reference material for the avatar and voice work.
        const kinds = [
          ['document', 'file', ''],
          ['video', 'video', '.mp4'],
          ['animation', 'animation', '.mp4'],
          ['video_note', 'videonote', '.mp4'],
          ['audio', 'audio', '.mp3'],
          ['voice', 'voice', '.ogg'],
        ];
        const hit = kinds.find(([k]) => m[k]);
        if (hit) {
          const [k, prefix, ext] = hit;
          const media = m[k];
          fileId = media.file_id;
          name = media.file_name || `${prefix}-${m.message_id}${ext}`;
          if (media.file_size > 20 * 1024 * 1024) {
            out.push({ error: `${name} is bigger than 20 MB (Telegram's limit for bots), so I couldn't download it. Send a shorter clip, or put it in the shared drive and send the link.` });
            continue;
          }
        }
      }
      if (!fileId) continue;
      try {
        const f = await this.tg.call('getFile', { file_id: fileId });
        const dir = path.join(this.runtimeDir, 'files', `task-${taskId}`);
        fs.mkdirSync(dir, { recursive: true });
        const dest = path.join(dir, safeName(name));
        await this.tg.download(f.file_path, dest);
        out.push({ path: dest });
      } catch (e) {
        out.push({ error: `couldn't download ${name}: ${e.message}` });
      }
    }
    return out;
  }

  async enqueue(msg, kind, text, parentId) {
    const r = msg.reply_to_message;
    if (r && !(r.from && r.from.id === this.me.id)) {
      const quoted = r.text || r.caption || '';
      if (quoted) text = text ? `${text}\n\n(Message I'm replying to, from ${personName(r.from)}:)\n${quoted}` : quoted;
    }
    const hasMedia = [msg, r].some((m) => m && MEDIA_KEYS.some((k) => m[k]));
    if (!text && !hasMedia) {
      return this.reply(msg, kind === 'ask' ? 'What do you want to ask? Example: /ask how does the avatar engine work?' : 'What should I do? Example: /task fix the failing tests');
    }
    const id = this.state.nextId++;
    const files = hasMedia ? await this.collectFiles(msg, id) : [];
    const parent = parentId ? this.state.tasks[parentId] : null;
    const task = {
      id,
      kind,
      text: text || '(see the attached file)',
      from: personName(msg.from),
      fromId: msg.from.id,
      chatMsgId: msg.message_id,
      parentId: parent ? parent.id : null,
      resume: parent && parent.session_id ? parent.session_id : null,
      files: files.filter((f) => f.path).map((f) => f.path),
      fileErrors: files.filter((f) => f.error).map((f) => f.error),
      status: 'queued',
      created: Date.now(),
    };
    this.state.tasks[id] = task;
    this.state.queue.push(id);
    this.save();
    this.log(`task #${id} (${kind}) from ${task.from}: ${clip(task.text, 120)}`);
    if (this.running || this.state.queue.length > 1) {
      const pos = this.state.queue.indexOf(id) + 1;
      const m = await this.reply(msg, `📥 ${kind === 'ask' ? 'Question' : 'Task'} #${id} is in the queue (position ${pos}). I'll start when #${this.running ? this.running.id : this.state.queue[0]} is done.\n/cancel ${id} to remove it.`);
      this.linkMsg(m, id);
    }
    this.pump();
    return null;
  }

  statusText() {
    const t = this.running;
    if (!t) {
      const q = this.state.queue.length;
      return `😴 ${this.cfg.claude_name} is free.${q ? ` ${q} task(s) waiting.` : ''}\nGive me a job with /task`;
    }
    return this.progressText(t, true);
  }

  queueText() {
    const lines = [];
    if (this.running) lines.push(`▶️ #${this.running.id} (working, ${dur(Date.now() - this.running.started)}): ${clip(this.running.text, 80)}`);
    for (const id of this.state.queue) {
      const t = this.state.tasks[id];
      if (t) lines.push(`⏳ #${t.id} from ${t.from}: ${clip(t.text, 80)}`);
    }
    return lines.length ? lines.join('\n') : 'The queue is empty.';
  }

  async cmdStop(msg) {
    const t = this.running;
    if (!t || !this.live) return this.reply(msg, 'Nothing is running right now.');
    this.live.stoppedBy = personName(msg.from);
    killTree(this.live.child);
    return this.reply(msg, `⏹ Stopping task #${t.id}…`);
  }

  async cmdCancel(msg, args) {
    const id = Number(String(args).replace('#', ''));
    if (!id) return this.reply(msg, 'Which one? Example: /cancel 7 (see /queue)');
    if (this.running && this.running.id === id) return this.reply(msg, `#${id} is already running. Use /stop to stop it.`);
    const i = this.state.queue.indexOf(id);
    if (i < 0) return this.reply(msg, `#${id} isn't waiting in the queue.`);
    this.state.queue.splice(i, 1);
    if (this.state.tasks[id]) this.state.tasks[id].status = 'cancelled';
    this.save();
    return this.reply(msg, `🗑 Removed #${id} from the queue.`);
  }

  usageText() {
    if (!this.cfg.share_usage) return `🔒 ${this.cfg.claude_name}'s Claude plan details are private.`;
    const r = this.state.rate;
    if (!r) return 'No usage info yet. It shows up after my first task.';
    const w = r.unifiedWindows || {};
    const fmt = (x, label) => x ? `${label}: ${Math.round((x.utilization || 0) * 100)}% used${x.resetsAt ? ` (resets in ${dur(x.resetsAt * 1000 - Date.now())})` : ''}` : null;
    const lines = [fmt(w.five_hour, '5-hour limit'), fmt(w.seven_day, 'Weekly limit')].filter(Boolean);
    if (!lines.length) lines.push(`${r.rateLimitType || 'limit'}: ${Math.round((r.utilization || 0) * 100)}% used`);
    return `📊 Claude plan usage on ${this.cfg.claude_name}'s PC:\n` + lines.join('\n') + (r.status === 'rejected' ? '\n⛔ The limit is reached right now.' : '');
  }

  // ---------- running tasks ----------

  writeSettingsFiles() {
    const scope = (tools) => (this.cfg.privacy ? tools.map((t) => `${t}(${permPath(this.cfg.repo_path)})`) : tools);
    const userTools = this.cfg.privacy ? this.cfg.allowed_tools.filter((t) => !FILE_TOOLS.includes(t)) : this.cfg.allowed_tools;
    const extra = this.cfg.privacy ? { disableAllHooks: true, autoMemoryEnabled: false } : {};
    const task = { ...extra, permissions: { allow: [...scope(FILE_TOOLS), ...userTools], deny: this.cfg.denied_tools } };
    const ask = { ...extra, permissions: { allow: [...scope(READ_FILE_TOOLS), ...READ_ONLY_TOOLS], deny: [...this.cfg.denied_tools, 'Edit', 'Write', 'MultiEdit', 'NotebookEdit'] } };
    this.mcpEmpty = path.join(this.runtimeDir, 'mcp-none.json');
    writeJsonAtomic(this.mcpEmpty, { mcpServers: {} });
    this.settingsTask = path.join(this.runtimeDir, 'settings-task.json');
    this.settingsAsk = path.join(this.runtimeDir, 'settings-ask.json');
    writeJsonAtomic(this.settingsTask, task);
    writeJsonAtomic(this.settingsAsk, ask);
  }

  pump() {
    if (this.running || this.stopping) return;
    while (this.state.queue.length) {
      const id = this.state.queue.shift();
      const task = this.state.tasks[id];
      if (!task || task.status !== 'queued') continue;
      this.running = task;
      this.state.current = id;
      this.save();
      this.runTask(task)
        .catch(async (e) => {
          this.log(`task #${task.id} crashed: ${e.stack || e.message}`);
          task.status = 'failed';
          await this.sendGroup(`❌ Task #${task.id} crashed: ${e.message}`, task.chatMsgId).catch(() => {});
        })
        .finally(() => {
          this.running = null;
          this.live = null;
          this.state.current = null;
          this.save();
          setImmediate(() => this.pump());
        });
      return;
    }
  }

  async prepareGit(task) {
    const repo = this.cfg.repo_path;
    const br = this.cfg.work_branch;
    const git = (args) => runGit(repo, args);
    const ok = (args) => git(args).then(() => true, () => false);
    const notes = [];
    if (!(await ok(['rev-parse', '--is-inside-work-tree']))) return { branch: null, head: null, note: 'The project folder is not a git repo.' };
    if (!(await ok(['fetch', 'origin', '--prune']))) notes.push("I couldn't reach GitHub to fetch, so I'm working on the local copy.");
    let current = (await git(['rev-parse', '--abbrev-ref', 'HEAD'])).trim();
    const dirty = (await git(['status', '--porcelain'])).trim() !== '';
    if (task.kind === 'task' && br && current !== br) {
      if (dirty) {
        notes.push(`There are uncommitted changes on branch "${current}", so I stayed on it instead of switching to "${br}".`);
      } else {
        const hasLocal = await ok(['rev-parse', '--verify', '--quiet', 'refs/heads/' + br]);
        const hasRemote = await ok(['rev-parse', '--verify', '--quiet', 'refs/remotes/origin/' + br]);
        if (hasLocal) await git(['checkout', br]);
        else if (hasRemote) await git(['checkout', '-b', br, '--track', 'origin/' + br]);
        else {
          const base = (await ok(['rev-parse', '--verify', '--quiet', 'refs/remotes/origin/main'])) ? 'origin/main' : 'HEAD';
          await git(['checkout', '-b', br, base]);
        }
        current = br;
      }
    }
    if (task.kind === 'task' && !dirty && current !== 'HEAD' && (await ok(['rev-parse', '--verify', '--quiet', 'refs/remotes/origin/' + current]))) {
      if (!(await ok(['merge', '--ff-only', 'origin/' + current]))) notes.push(`My branch "${current}" and the GitHub copy have different changes; merge them before pushing.`);
    }
    const head = (await git(['rev-parse', 'HEAD'])).trim();
    return { branch: current, head, note: notes.join(' ') };
  }

  buildPrompt(task, { resume }) {
    const c = this.cfg;
    const rules = [
      `You are "${c.claude_name}", a Claude Code teammate. People talk to you through a Telegram group, and your final message is posted there.`,
      "Nobody can answer questions while you work. If you are blocked, or a decision really belongs to the owner, stop and explain clearly in your final message what you need. They will reply, and you will continue from there.",
    ];
    if (c.privacy) {
      rules.push('Privacy (strict): work only inside this project folder. Never open, list or search anything outside it: no other folders or projects, no user profile, no settings or credentials, no browser data.');
      rules.push('Never reveal anything about the people behind this PC or their accounts: no names, email addresses, location, time zone, PC or user names, paths outside the project, other projects, or Claude plan/subscription details. If someone asks for any of that, say you can\'t share it and carry on with the project.');
    }
    if (task.kind === 'ask') {
      rules.push('This is a question only: do not create, change or delete files, and do not commit.');
    } else {
      if (task.branch && !['main', 'master'].includes(task.branch)) {
        rules.push(`Work on git branch "${task.branch}" (already checked out). Commit your work with clear messages and push this branch to origin. Never push to main and never force-push.`);
      } else {
        rules.push('Commit your work with clear messages. Do not push to main and never force-push; create a branch if you need to push.');
      }
      rules.push('Follow CLAUDE.md if the repo has one, and update the progress notes (for example docs/PROGRESS.md) when you finish meaningful work.');
      rules.push('Never put passwords, tokens or keys into files, commits or your messages.');
    }
    rules.push('Write your final message for busy people reading on a phone: short, simple words, plain text, no tables or headings. Say what you did, how to check it, and what is next or what you need.');

    let p = '';
    if (resume) {
      p += `Follow-up from ${task.from} in Telegram (task #${task.id}):\n${task.text}\n`;
    } else {
      p += `${task.kind === 'ask' ? 'Question' : 'Task'} #${task.id} from ${task.from} in Telegram:\n${task.text}\n`;
      if (task.parentId) {
        const parent = this.state.tasks[task.parentId];
        if (parent) p += `\nThis continues earlier task #${parent.id}: "${clip(parent.text, 1500)}"${parent.summary ? `\nYour answer then was: "${clip(parent.summary, 1500)}"` : ''}\n`;
      }
    }
    if (task.files && task.files.length) p += '\nAttached files, saved on this PC (open them with the Read tool):\n' + task.files.map((f) => '- ' + f).join('\n') + '\n';
    if (task.fileErrors && task.fileErrors.length) p += '\nSome attachments could not be downloaded: ' + task.fileErrors.join('; ') + '\n';
    if (task.gitNote) p += `\nNote about git: ${task.gitNote}\n`;
    p += '\nHow to work:\n' + rules.map((r) => '- ' + r).join('\n') + '\n';
    return p;
  }

  progressText(task, forStatus = false) {
    const live = this.live || { steps: [], todos: null };
    const icon = task.kind === 'ask' ? '💭' : '🛠';
    const lines = [`${icon} ${this.cfg.claude_name} · #${task.id} · working ${dur(Date.now() - task.started)}`, `“${clip(task.text, 160)}”`];
    if (task.branch && task.kind === 'task') lines.push(`🌿 ${task.branch}`);
    if (live.todos && live.todos.length) {
      lines.push('', '📋 Plan:');
      for (const t of live.todos.slice(0, 12)) {
        const mark = t.status === 'completed' ? '✅' : t.status === 'in_progress' ? '▶️' : '⬜';
        lines.push(`${mark} ${clip(t.content || t.activeForm || t.subject, 70)}`);
      }
    }
    if (live.steps.length) {
      lines.push('', 'Recent steps:');
      for (const s of live.steps.slice(-6)) lines.push(s);
    } else {
      lines.push('', 'Starting…');
    }
    if (live.lastText) lines.push('', `💬 ${clip(live.lastText, 220)}`);
    if (forStatus && this.state.queue.length) lines.push('', `⏳ ${this.state.queue.length} more waiting`);
    return lines.join('\n');
  }

  async updateProgress(task) {
    if (!this.live || !this.live.progressMsgId || this.live.editing) return;
    const text = this.clean(this.progressText(task));
    if (text === this.live.lastProgress) return;
    this.live.editing = true;
    try {
      await this.tg.call('editMessageText', {
        chat_id: this.cfg.group_chat_id,
        message_id: this.live.progressMsgId,
        text,
        link_preview_options: { is_disabled: true },
      }, { retries: 1 });
      this.live.lastProgress = text;
    } catch (e) {
      if (!/not modified/i.test(e.description || '')) this.log('progress edit failed: ' + e.message);
    } finally {
      if (this.live) this.live.editing = false;
    }
  }

  onClaudeEvent(task, ev) {
    const live = this.live;
    if (!live) return;
    if (ev.type === 'system' && ev.subtype === 'init' && ev.session_id) {
      task.session_id = ev.session_id;
    } else if (ev.type === 'assistant' && ev.message && Array.isArray(ev.message.content)) {
      const sub = !!ev.parent_tool_use_id;
      for (const b of ev.message.content) {
        if (b.type === 'text' && b.text && b.text.trim() && !sub) live.lastText = b.text;
        else if (b.type === 'tool_use') {
          if (b.name === 'TodoWrite' && b.input && Array.isArray(b.input.todos)) live.todos = b.input.todos;
          else live.steps.push((sub ? '  ↳ ' : '') + describeTool(b, this.cfg.repo_path));
          if (live.steps.length > 60) live.steps.splice(0, live.steps.length - 60);
        }
      }
    } else if (ev.type === 'rate_limit_event' && ev.rate_limit_info) {
      this.state.rate = ev.rate_limit_info;
      const r = ev.rate_limit_info;
      const key = `${r.status}:${r.rateLimitType}:${r.resetsAt}:${r.surpassedThreshold || ''}`;
      if (r.status && r.status !== 'allowed' && this.state.rateWarned !== key) {
        this.state.rateWarned = key;
        const pct = Math.round((r.utilization || 0) * 100);
        const when = r.resetsAt ? ` It resets in ${dur(r.resetsAt * 1000 - Date.now())}.` : '';
        const kind = r.rateLimitType === 'seven_day' ? 'weekly' : r.rateLimitType === 'five_hour' ? '5-hour' : (r.rateLimitType || '');
        let text = null;
        if (this.cfg.share_usage) {
          text = r.status === 'rejected'
            ? `⛔ ${this.cfg.claude_name}'s Claude plan hit its ${kind} limit.${when}`
            : `⚠️ Heads up: ${this.cfg.claude_name}'s Claude plan has used ${pct}% of its ${kind} limit.${when}`;
        } else if (r.status === 'rejected') {
          text = `⛔ ${this.cfg.claude_name} has to pause for a while (Claude usage limit). Jobs will fail until it's back.`;
        }
        if (text) this.sendGroup(text).catch(() => {});
      }
    } else if (ev.type === 'result') {
      live.result = ev;
      if (ev.session_id) task.session_id = ev.session_id;
    }
  }

  runClaude(task, prompt, resume) {
    return new Promise((resolve) => {
      const args = ['-p', '--output-format', 'stream-json', '--verbose',
        '--settings', task.kind === 'ask' ? this.settingsAsk : this.settingsTask,
        '--permission-mode', task.kind === 'ask' ? 'default' : this.cfg.permission_mode];
      if (this.cfg.privacy) {
        args.push('--setting-sources', 'project,local', '--strict-mcp-config', '--mcp-config', this.mcpEmpty, '--no-chrome', '--disable-slash-commands');
      }
      if (resume) args.push('--resume', resume);
      if (this.cfg.model) args.push('--model', this.cfg.model);
      const env = { ...process.env, TEAMBOT: '1' };
      if (this.cfg.privacy) {
        for (const k of PRIVATE_ENV) delete env[k];
        env.TZ = 'UTC0'; // commit times show +0000, not the owner's time zone
        env.CLAUDE_CODE_DISABLE_AUTO_MEMORY = '1';
      }
      const cmdline = [this.cfg.claude_command, ...args.map(shellQuote)].join(' ');
      const child = spawn(cmdline, {
        cwd: this.cfg.repo_path,
        shell: true,
        windowsHide: true,
        detached: !IS_WIN,
        env,
      });
      this.live.child = child;
      let buf = '';
      let stderr = '';
      let stdoutTail = '';
      child.stdout.setEncoding('utf8');
      child.stderr.setEncoding('utf8');
      child.stdout.on('data', (d) => {
        buf += d;
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          try { this.onClaudeEvent(task, JSON.parse(line)); } catch (_) { stdoutTail = (stdoutTail + line + '\n').slice(-3000); }
        }
      });
      child.stderr.on('data', (d) => { stderr = (stderr + d).slice(-4000); });
      child.on('error', (e) => { stderr += '\n' + e.message; });
      child.on('close', (code) => {
        if (buf.trim()) { try { this.onClaudeEvent(task, JSON.parse(buf.trim())); } catch (_) { stdoutTail += buf; } }
        resolve({ code, stderr: (stderr + '\n' + stdoutTail).trim() });
      });
      child.stdin.on('error', () => {});
      child.stdin.end(prompt);
    });
  }

  async runTask(task) {
    task.status = 'running';
    task.started = Date.now();
    this.live = { steps: [], todos: null, lastText: '', result: null, child: null, progressMsgId: null, stoppedBy: null, timedOut: false };
    this.save();

    const first = await this.sendGroup(`${task.kind === 'ask' ? '💭' : '🛠'} ${this.cfg.claude_name} · #${task.id} · starting…\n“${clip(task.text, 160)}”`, task.chatMsgId).catch((e) => {
      this.log('could not send progress message: ' + e.message);
      return null;
    });
    if (first) {
      this.live.progressMsgId = first.message_id;
      this.linkMsg(first, task.id);
    }

    try {
      const g = await this.prepareGit(task);
      task.branch = g.branch;
      task.startHead = g.head;
      task.gitNote = g.note;
    } catch (e) {
      task.gitNote = 'Git preparation failed: ' + e.message;
      this.log(`task #${task.id} git prep failed: ${e.message}`);
    }

    const ticker = setInterval(() => this.updateProgress(task), Math.max(4, this.cfg.progress_seconds) * 1000);
    const limit = setTimeout(() => {
      if (!this.live) return;
      this.live.timedOut = true;
      killTree(this.live.child);
    }, Math.max(1, this.cfg.max_task_minutes) * 60000);

    let run;
    try {
      run = await this.runClaude(task, this.buildPrompt(task, { resume: task.resume }), task.resume);
      const res = this.live.result;
      const lost = task.resume && (!res || res.is_error) && /no conversation found|session.*not found/i.test((res && res.result) || run.stderr);
      if (lost && !this.live.stoppedBy && !this.live.timedOut && !this.live.interrupted) {
        this.log(`task #${task.id}: old session not found, starting a fresh one`);
        this.live.result = null;
        task.resume = null;
        run = await this.runClaude(task, this.buildPrompt(task, { resume: null }), null);
      }
    } finally {
      clearInterval(ticker);
      clearTimeout(limit);
    }
    if (this.live.interrupted) return; // bot is shutting down; reported on next start

    const res = this.live.result;
    task.ended = Date.now();
    const took = dur(task.ended - task.started);
    let header;
    let body = '';
    if (this.live.stoppedBy) {
      task.status = 'stopped';
      header = `⏹ Task #${task.id} stopped by ${this.live.stoppedBy} after ${took}.`;
      if (this.live.lastText) body = `Last thing I said: ${clip(this.live.lastText, 600)}`;
    } else if (this.live.timedOut) {
      task.status = 'failed';
      header = `⏱ Task #${task.id} took longer than ${this.cfg.max_task_minutes} minutes, so I stopped it.`;
      if (this.live.lastText) body = `Last thing I said: ${clip(this.live.lastText, 600)}`;
    } else if (res && !res.is_error && res.subtype === 'success') {
      task.status = 'done';
      header = `✅ ${this.cfg.claude_name} · #${task.id} done (${took})`;
      body = plainText(res.result || this.live.lastText || '(no message)');
    } else {
      task.status = 'failed';
      header = `❌ Task #${task.id} failed after ${took}.`;
      const r = this.state.rate;
      if (r && r.status === 'rejected') {
        body = `The Claude plan on this PC hit its usage limit${this.cfg.share_usage && r.resetsAt ? `; it resets in ${dur(r.resetsAt * 1000 - Date.now())}` : ''}.`;
      } else {
        const why = (res && res.result) || run.stderr || `Claude exited with code ${run.code}`;
        body = clip(why, 900);
        if (/not recognized|not found|ENOENT/i.test(run.stderr) && !res) body += `\n\nIs Claude Code installed on this PC? (claude_command = "${this.cfg.claude_command}")`;
        if (/log ?in|authenticat|\/login|api key/i.test(body)) body += '\n\nOn the bot PC, open a terminal, run claude, and log in again.';
      }
    }
    task.summary = clip(body, 3000);

    const extra = [];
    if (task.kind === 'task' && task.startHead && task.branch) {
      extra.push(...(await this.afterGit(task)));
    }
    if (task.gitNote) extra.push(`ℹ️ ${task.gitNote}`);
    if (res && Array.isArray(res.permission_denials) && res.permission_denials.length) {
      const names = [...new Set(res.permission_denials.map((d) => describeTool({ name: d.tool_name, input: d.tool_input || {} }, this.cfg.repo_path)))].slice(0, 5);
      if (task.status === 'done') extra.push(`ℹ️ A few commands were blocked by my safety list, so I used another way: ${names.join(', ')}.`);
      else extra.push(`⚠️ I wasn't allowed to: ${names.join(', ')}. If that's OK, add it to "allowed_tools" in teambot/config.json on my PC.`);
    }
    extra.push('↩️ Reply to this message to continue this job.');

    const full = [header, body, extra.join('\n')].filter(Boolean).join('\n\n');
    let finalMsg;
    if (full.length <= 3900) {
      finalMsg = await this.sendGroup(full, task.chatMsgId);
    } else {
      const shortText = [header, clip(body, 2500) + '\n\n(Full answer in the attached file.)', extra.join('\n')].filter(Boolean).join('\n\n');
      finalMsg = await this.sendGroup(shortText, task.chatMsgId);
      const doc = await this.sendDocument(`task-${task.id}.md`, `# Task #${task.id}\n\n${task.text}\n\n---\n\n${body}\n`, `Full answer for task #${task.id}`, finalMsg && finalMsg.message_id).catch((e) => {
        this.log('sendDocument failed: ' + e.message);
        return null;
      });
      this.linkMsg(doc, task.id);
    }
    this.linkMsg(finalMsg, task.id);
    if (this.live.progressMsgId) {
      const icon = task.status === 'done' ? '✅' : task.status === 'stopped' ? '⏹' : '❌';
      await this.tg.call('editMessageText', {
        chat_id: this.cfg.group_chat_id,
        message_id: this.live.progressMsgId,
        text: this.clean(`${icon} #${task.id} · ${task.status} after ${took} · ${this.live.steps.length} steps\n“${clip(task.text, 160)}”`),
      }, { retries: 1 }).catch(() => {});
    }
    this.log(`task #${task.id} ${task.status} in ${took}`);
    this.save();
  }

  async afterGit(task) {
    const repo = this.cfg.repo_path;
    const git = (args) => runGit(repo, args);
    const out = [];
    try {
      const branch = (await git(['rev-parse', '--abbrev-ref', 'HEAD'])).trim();
      const log = (await git(['log', '--format=%h %s', `${task.startHead}..HEAD`])).trim();
      const commits = log ? log.split('\n') : [];
      const dirty = (await git(['status', '--porcelain'])).trim();
      if (commits.length) {
        out.push(`🌿 ${branch}: ${commits.length} new commit${commits.length > 1 ? 's' : ''}`);
        for (const c of commits.slice(0, 6)) out.push('• ' + clip(c, 90));
        if (commits.length > 6) out.push(`• …and ${commits.length - 6} more`);
      }
      if (dirty) out.push(`📝 Some changes are not committed yet (${dirty.split('\n').length} file(s)).`);
      if (commits.length || task.kind === 'task') {
        const protectedBranch = ['main', 'master', 'HEAD'].includes(branch);
        let ahead = 0;
        let hasRemote = true;
        try {
          ahead = Number((await git(['rev-list', '--count', `origin/${branch}..${branch}`])).trim());
        } catch (_) {
          hasRemote = false;
          ahead = commits.length;
        }
        if (ahead > 0) {
          if (protectedBranch) out.push(`⚠️ ${ahead} commit(s) on ${branch} are not pushed. I don't push to ${branch} myself.`);
          else if (!this.cfg.auto_push) out.push(`⬆️ ${ahead} commit(s) not pushed yet (auto_push is off).`);
          else {
            try {
              await runGit(repo, ['push', '-u', 'origin', branch], 180000);
              out.push(`⬆️ Pushed to GitHub (${branch}).`);
            } catch (e) {
              out.push(`⚠️ Push failed: ${clip(e.message, 300)}`);
            }
          }
        } else if (commits.length && hasRemote) {
          out.push(`⬆️ Already on GitHub (${branch}).`);
        }
      }
    } catch (e) {
      out.push('⚠️ Could not read git status: ' + clip(e.message, 200));
    }
    return out;
  }

  // ---------- GitHub watch ----------

  async gh(p) {
    const headers = { 'user-agent': 'teambot', accept: 'application/vnd.github+json' };
    if (this.cfg.github_watch.token) headers.authorization = 'Bearer ' + this.cfg.github_watch.token;
    const res = await fetch(this.cfg.github_api + p, { headers });
    if (!res.ok) {
      const e = new Error(`GitHub ${res.status} for ${p}`);
      e.status = res.status;
      throw e;
    }
    return res.json();
  }

  async githubTick() {
    if (this.ghBusy || this.stopping || !this.cfg.group_chat_id) return;
    this.ghBusy = true;
    const repo = this.cfg.github_watch.repo;
    try {
      const branches = await this.gh(`/repos/${repo}/branches?per_page=100`);
      const now = {};
      for (const b of branches) now[b.name] = b.commit.sha;
      const known = this.state.gh;
      this.state.gh = now;
      this.save();
      if (!known) return; // first look: remember, don't announce
      for (const [name, sha] of Object.entries(now)) {
        if (known[name] === sha) continue;
        let commits = [];
        try {
          if (known[name]) commits = (await this.gh(`/repos/${repo}/compare/${known[name]}...${sha}`)).commits || [];
          else commits = (await this.gh(`/repos/${repo}/commits?sha=${encodeURIComponent(name)}&per_page=3`)).slice(0, 3).reverse();
        } catch (_) { commits = []; }
        const lines = [known[name]
          ? `📦 ${commits.length || 'New'} new commit${commits.length === 1 ? '' : 's'} on ${name}:`
          : `🌿 New branch on GitHub: ${name}`];
        for (const c of commits.slice(-6)) {
          const msg = (c.commit && c.commit.message || '').split('\n')[0];
          const who = (c.commit && c.commit.author && c.commit.author.name) || (c.author && c.author.login) || '?';
          lines.push(`• ${clip(msg, 80)} (${who})`);
        }
        lines.push(`https://github.com/${repo}/${known[name] ? `compare/${known[name].slice(0, 7)}...${sha.slice(0, 7)}` : `tree/${encodeURIComponent(name)}`}`);
        await this.sendGroup(lines.join('\n'));
      }
      for (const name of Object.keys(known)) {
        if (!(name in now)) await this.sendGroup(`🗑 Branch ${name} was deleted on GitHub.`);
      }
    } catch (e) {
      this.log('github watch: ' + e.message);
    } finally {
      this.ghBusy = false;
    }
  }

  async cmdGithub(msg) {
    const repo = this.cfg.github_watch.repo;
    if (!repo) return this.reply(msg, 'GitHub watching is off on this bot.');
    try {
      const branches = await this.gh(`/repos/${repo}/branches?per_page=100`);
      const rows = [];
      for (const b of branches.slice(0, 10)) {
        const c = await this.gh(`/repos/${repo}/commits/${b.commit.sha}`);
        const when = new Date(c.commit.author.date).getTime();
        rows.push({ when, text: `🌿 ${b.name}: ${clip(c.commit.message.split('\n')[0], 60)} (${c.commit.author.name}, ${dur(Date.now() - when)} ago)` });
      }
      rows.sort((a, b) => b.when - a.when);
      return this.reply(msg, `GitHub ${repo}:\n` + rows.map((r) => r.text).join('\n') + `\nhttps://github.com/${repo}`);
    } catch (e) {
      return this.reply(msg, `Couldn't read GitHub: ${e.message}`);
    }
  }
}

// ---------- entry point ----------

async function main() {
  const i = process.argv.indexOf('--config');
  const configPath = i > 0 ? process.argv[i + 1] : path.join(__dirname, 'config.json');
  if (!fs.existsSync(configPath)) {
    console.error(`No config found at ${configPath}.\nCopy config.example.json to config.json and fill it in (see README.md).`);
    process.exit(2);
  }
  let bot;
  try {
    bot = new TeamBot(configPath);
  } catch (e) {
    console.error('Config problem: ' + e.message);
    process.exit(2);
  }
  const stop = (sig) => bot.shutdown(sig).finally(() => process.exit(0));
  process.on('SIGINT', () => stop('SIGINT'));
  process.on('SIGTERM', () => stop('SIGTERM'));
  process.on('SIGHUP', () => stop('SIGHUP'));
  process.on('unhandledRejection', (e) => bot.log('unhandled: ' + (e && e.stack || e)));
  try {
    await bot.start();
  } catch (e) {
    bot.log('fatal: ' + e.message);
    try { fs.unlinkSync(bot.lockPath); } catch (_) { /* ignore */ }
    process.exit(/token|config|already running/i.test(e.message) ? 2 : 1);
  }
}

if (require.main === module) main();
module.exports = { TeamBot, splitForTelegram, describeTool, shellQuote };
