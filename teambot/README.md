# TeamBot: give jobs to Claude Code from a Telegram group

One Telegram group for the team: people chat normally, and each Claude has its own bot.

```
You / friend in the group:  /task fix the failing tests
Bot (live):                 🛠 Claude 2 · #4 · working 3m 10s   (plan, steps)
Bot (when done):            ✅ done: what it did, how to check, what's next
                            🌿 claude2: 2 new commits · ⬆️ Pushed to GitHub
Anyone replies to it:       "also add a test for X"   → same job continues
GitHub watcher:             📦 3 new commits on main …
```

- Runs on the PC of whoever's Claude Code subscription does the work. Each PC = its own bot.
- Only people the owner allows can give jobs, and only inside the team group.
- Each bot works on its own git branch (for example `claude2`) and never pushes to `main`.
- No installs besides **Node.js 18+**, **git** and **Claude Code** (logged in).

## Commands

| In the group | What happens |
|---|---|
| `/task <what to do>` | A job that can change the project. Claude commits + pushes to its branch. |
| `/ask <question>` | A question only. Claude reads the project but changes nothing. |
| `@BotName <what to do>` | Same as `/task`. |
| Reply to any bot message | Continue that same job. Claude remembers it. |
| Photo/file/video/voice with `/task` caption | Claude gets the file too (screenshots, logs, reference photos, clips, voice samples). One file per message, 20 MB max (Telegram bot limit). Saved only in `teambot/runtime/` (not in git). |
| `/task` as a reply to someone's message | That message becomes the job. |
| `/status` `/queue` `/stop` `/cancel 7` | See / control the work. One job at a time, the rest wait in line. |
| `/github` | Latest pushes on every branch. |
| `/usage` | How much of the Claude plan is used on that PC. |
| `/allow` `/deny` (reply to someone) `/users` | Owner only: who can give jobs. |
| `/id` | Shows your Telegram ID. |

With **two bots** in the group, set `"answer_plain_commands": false` on the second one, and talk
to it with `/task@ItsBotName …` or `@ItsBotName …`. Plain `/task` then goes to the first bot.

## Setup (about 10 minutes, once per PC)

### 1. Create the bot (on your phone)
1. In Telegram, open **@BotFather** → send `/newbot`.
2. Name: for example `Claude 2`. Username: anything ending in `bot`, for example `aimodel_claude2_bot`.
3. BotFather replies with a **token** (looks like `123456789:AAH...`). Keep it secret.

### 2. Create the group
1. New group → add your friend and the bot.
2. Group info → Edit → **Administrators** → add the bot as admin (so it sees replies and mentions).
   No special rights are needed; you can untick everything.

### 3. Set up the PC that runs the bot
1. Get the project: `git clone https://github.com/N64Mario/Aimodel.git` (or `git pull` if you have it).
2. Make sure `claude` works in a terminal there (logged in), and that `git push` works for this repo.
3. In the `teambot` folder, copy `config.example.json` to **`config.json`** and fill in:
   - `bot_token`: the token from BotFather
   - `claude_name`: how the bot calls itself, for example `Claude 2`
   - `work_branch`: this bot's branch, for example `claude2`
   - `repo_path`: leave `..` (the project folder)
4. Double-click **`start.bat`**. The window shows a line like `/pair 482913`.

### 4. Connect it
1. In the group, the owner sends `/pair 482913` (the code from the window). The sender becomes the owner.
2. Your friend sends `/id` in the group; the owner replies to that message with `/allow`.
3. Test: `/task say hello and explain what this project is in 3 lines`.

`config.json` is never committed (it's in `.gitignore`), so the token stays on that PC.

### Start it automatically with Windows (optional)
Press `Win + R`, type `shell:startup`, Enter. In that folder: right-click → New → Shortcut → pick
`teambot\start.bat`. Close the window to stop the bot.

## Privacy (on by default: `"privacy": true`)

The Claude that the bot starts can only work on **this project**:
- File tools (read, search, edit) only work inside the project folder. Other folders, other
  projects and the user profile are blocked.
- None of the PC owner's own Claude setup is loaded: no connectors (Gmail, Drive, Calendar…),
  no Chrome, no hooks, no plugins or skills, no memory.
- Commands that could peek outside the project (`git -C`, `git config --global`, `python -c`,
  `node -e`, …) are blocked. `cat`, `ls`, `curl`, `ssh` etc. are not allowed at all.
- Claude is told never to share names, emails, location, time zone, PC name, other projects or
  plan details, and to refuse if asked.
- A last filter blanks out the owner's Claude account email/name, git name/email, Windows user
  name, PC name and home folder in **every** message to Telegram (shown as `[hidden]`). Add more
  words to `"redact"` if you like.
- Plan usage stays private (`"share_usage": false`). The group only hears "paused" when the
  limit is hit.
- Commits made by the bot use UTC time, so no time zone shows on GitHub.

Honest limit: Claude can still run the project's own code (python/node/uv) and that code runs as
you. So only `/allow` people you trust, and keep `allowed_tools` small. For RunPod tests add
`"Bash(ssh *)"` to `allowed_tools` on that PC only when needed.

## Settings (config.json)

| Setting | Meaning |
|---|---|
| `auto_push` | Push the branch after each job if Claude forgot (never `main`). Default on. |
| `model` | Empty = your normal Claude model. Or `sonnet`, `haiku`, `opus`. |
| `permission_mode` | `acceptEdits` (default): edit files + only the commands in `allowed_tools`. `bypassPermissions` = Claude may run anything: only if you trust everyone in the group. |
| `allowed_tools` / `denied_tools` | Safety lists. The defaults allow git, uv, python, tests, ssh, node; they block force-push, pushing to main, `git reset --hard`, `rm -rf`. If the bot says "I wasn't allowed to …", add that command here. |
| `max_task_minutes` | A job is stopped after this long (default 180). |
| `github_watch` | Posts new pushes to the group. Turn it on in **one** bot only. For a private repo add a read-only GitHub token. |

To move the bot to another group: set `group_chat_id` to `null`, restart, and `/pair` again.

## How it works (for the Claude reading this)

`teambot.js` long-polls the Telegram Bot API (no webhook, no server, works behind home routers).
Each job runs `claude -p --output-format stream-json` in `repo_path` with a generated settings
file (`runtime/<name>/settings-task.json`, from `allowed_tools`/`denied_tools`). Progress comes
from the stream (tool calls, TodoWrite plan, rate-limit events). Follow-ups use `--resume
<session_id>`; if that session is gone, a fresh run gets the earlier task + answer as context.
State (queue, sessions, message↔job links) lives in `runtime/<name>/state.json`, so a restart
keeps the queue and reports a job that was cut off. Logs: `runtime/<name>/teambot.log`.

Note: Telegram bots can't read other bots' messages, so two Claudes don't talk to each other
directly. They share work through git (branches, `docs/PROGRESS.md`), and people pass messages
along: for example "@Claude1Bot review what Claude 2 pushed on claude2".

Tests: `node teambot/test/selftest.js` (fake Telegram + fake Claude + real git, no accounts needed).
