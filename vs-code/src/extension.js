// dist/extension.js
const vscode = require('vscode');
const fetch = require('node-fetch');

/**
 * Simple VS Code extension in plain JS.
 * - Command: slm.fixSelection  (SLM: Fix Selection)
 * - Inline completion provider for python
 */

function getConfig() {
  const cfg = vscode.workspace.getConfiguration('slm');
  return {
    apiUrl: cfg.get('apiUrl') || 'http://localhost:8000/suggest',
    maxTokens: cfg.get('maxTokens') || 200
  };
}

async function callSLM(payload) {
  try {
    const cfg = getConfig();
    const res = await fetch(cfg.apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      const text = await res.text();
      console.error('SLM API error', res.status, text);
      return null;
    }
    const data = await res.json();
    return data;
  } catch (err) {
    console.error('Failed to call SLM', err);
    return null;
  }
}

function activate(context) {
  // register command
  const fixCmd = vscode.commands.registerCommand('slm.fixSelection', async function () {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      vscode.window.showInformationMessage('No active editor');
      return;
    }
    const sel = editor.selection;
    const text = editor.document.getText(sel);
    if (!text) {
      vscode.window.showInformationMessage('No selection to fix');
      return;
    }

    const payload = {
      code_context: text,
      intent: 'fix',
      max_tokens: getConfig().maxTokens
    };

    const resp = await callSLM(payload);
    if (!resp || !resp.suggestion) {
      vscode.window.showErrorMessage('No suggestion from SLM');
      return;
    }

    await editor.edit((eb) => {
      eb.replace(sel, resp.suggestion);
    });

    vscode.window.showInformationMessage('SLM: selection fixed');
  });

  context.subscriptions.push(fixCmd);

  // inline completion provider
  const provider = {
    provideInlineCompletionItems: async function (document, position, contextToken, cancelToken) {
      try {
        const startOffset = document.offsetAt(position) - 4000;
        const safeStart = Math.max(0, startOffset);
        const range = new vscode.Range(document.positionAt(safeStart), position);
        const code_context = document.getText(range);

        const payload = {
          code_context,
          cursor_line: position.line,
          cursor_col: position.character,
          intent: 'complete',
          max_tokens: getConfig().maxTokens
        };

        const resp = await callSLM(payload);
        if (!resp || !resp.suggestion) return null;

        const item = new vscode.InlineCompletionItem(resp.suggestion);
        return new vscode.InlineCompletionList([item]);
      } catch (err) {
        console.error('Inline completion failed', err);
        return null;
      }
    }
  };

  const disposableProvider = vscode.languages.registerInlineCompletionItemProvider({ language: 'python' }, provider);
  context.subscriptions.push(disposableProvider);
}

function deactivate() {
  // cleanup if needed
}

module.exports = {
  activate,
  deactivate
};
