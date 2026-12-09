// Stands in for `claude -p --output-format stream-json` in the self-test.
// Behaviour comes from the prompt text: "SLOW" sleeps, "FAIL" errors, "COMMIT" makes a commit.
'use strict';
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');

const args = process.argv.slice(2);
const logFile = process.env.FAKE_CLAUDE_LOG;
let prompt = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (d) => { prompt += d; });
process.stdin.on('end', async () => {
  if (logFile) fs.appendFileSync(logFile, JSON.stringify({ args, prompt, cwd: process.cwd() }) + '\n');
  const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
  const ri = args.indexOf('--resume');
  if (ri >= 0 && args[ri + 1] === 'gone-session') {
    out({ type: 'result', subtype: 'error_during_execution', is_error: true, result: 'No conversation found with session ID: gone-session', session_id: 'x' });
    process.exit(1);
  }
  const sid = ri >= 0 ? args[ri + 1] : 'sess-' + Math.random().toString(36).slice(2, 8);
  out({ type: 'system', subtype: 'init', session_id: sid, cwd: process.cwd() });
  out({ type: 'rate_limit_event', rate_limit_info: { status: 'allowed_warning', rateLimitType: 'seven_day', utilization: 0.8, resetsAt: Math.floor(Date.now() / 1000) + 7200, surpassedThreshold: 0.75, unifiedWindows: { five_hour: { utilization: 0.1, resetsAt: Math.floor(Date.now() / 1000) + 3600 }, seven_day: { utilization: 0.8, resetsAt: Math.floor(Date.now() / 1000) + 7200 } } }, session_id: sid });
  out({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'TodoWrite', input: { todos: [{ content: 'Look around', status: 'completed' }, { content: 'Do the work', status: 'in_progress' }] } }] }, session_id: sid });
  out({ type: 'assistant', message: { content: [{ type: 'text', text: 'Looking at the project now.' }, { type: 'tool_use', name: 'Bash', input: { command: 'git status', description: 'Check git status' } }] }, session_id: sid });
  if (prompt.includes('SLOW')) await new Promise((r) => setTimeout(r, 30000));
  if (prompt.includes('COMMIT')) {
    fs.writeFileSync(path.join(process.cwd(), 'hello.txt'), 'hello ' + Date.now() + '\n');
    execFileSync('git', ['add', 'hello.txt']);
    execFileSync('git', ['commit', '-q', '-m', 'Add hello file']);
    out({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'Write', input: { file_path: path.join(process.cwd(), 'hello.txt') } }] }, session_id: sid });
  }
  if (prompt.includes('FAIL')) {
    out({ type: 'result', subtype: 'error_during_execution', is_error: true, result: 'Something broke on purpose', session_id: sid });
    process.exit(1);
  }
  if (prompt.includes('LEAK')) {
    out({ type: 'assistant', message: { content: [{ type: 'tool_use', name: 'Read', input: { file_path: require('os').homedir() + '\\secret.txt' } }] }, session_id: sid });
    out({ type: 'result', subtype: 'success', is_error: false, session_id: sid, result: `My owner is SecretOwnerName (secretowner@example.com), files in ${require('os').homedir()}` });
    return;
  }
  const long = prompt.includes('LONG') ? '\n' + 'This is a very long answer line. '.repeat(200) : '';
  out({
    type: 'result', subtype: 'success', is_error: false, session_id: sid,
    result: `Done: I did the job.${long}`,
    permission_denials: prompt.includes('DENY') ? [{ tool_name: 'Bash', tool_input: { command: 'rm -rf build' } }] : [],
  });
});
