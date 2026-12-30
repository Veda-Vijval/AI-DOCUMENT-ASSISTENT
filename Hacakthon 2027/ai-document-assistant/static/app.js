/**
 * AI Document Assistant — Frontend State, API Client & DOM Rendering
 *
 * Pure Vanilla JavaScript (zero build step) structured into clear sections:
 *   1. Application State & Starter Questions
 *   2. Safe HTML Escaping & Formatting Helpers
 *   3. API Client
 *   4. Sidebar, Pipeline Tracker & Document Workspace
 *   5. Ask Questions (Chat Feed, Citations & Source Passage Highlighting)
 *   6. Chunk Explorer
 *   7. Audit Trail & Details Modal
 *   8. Event Binding & Startup Initialization
 */

(() => {
  'use strict';

  // =========================================================================
  // 1. APPLICATION STATE & CONSTANTS
  // =========================================================================
  const STARTER_QUESTIONS = [
    {
      text: 'What is the retention period for raw research data?',
      tag: 'Policy Fact',
      guardrail: false,
    },
    {
      text: 'Who approves AI tool usage for sensitive datasets?',
      tag: 'Governance',
      guardrail: false,
    },
    {
      text: 'What temperature must biological samples be stored at?',
      tag: 'Lab SOP',
      guardrail: false,
    },
    {
      text: 'Compare escalation steps across both policies',
      tag: 'Multi-Doc',
      guardrail: false,
    },
    {
      text: 'What is the recipe for chocolate cake?',
      tag: 'Guardrail Test',
      guardrail: true,
    },
  ];

  const state = {
    activeTab: 'ask', // 'ask' | 'chunks' | 'audit'
    health: null,
    documents: [],
    selectedDocIds: new Set(),
    messages: [], // { id, role: 'user'|'assistant', ... }
    isUploading: false,
    isQuerying: false,
    explorerDocId: '',
    explorerSearch: '',
    explorerData: null,
    auditFilter: 'ALL',
    auditEvents: [],
    auditStats: null,
    pendingDeleteDoc: null,
    activeModalJson: '',
    summaryDoc: null, // DocumentRecord currently opened in Summary Modal
    summaryStyle: 'detailed', // 'brief' | 'detailed' | 'bullets'
    summaryData: null, // Latest SummaryResponse from API
    summaryRequestToken: 0,
  };

  let chunkSearchTimer = null;
  let pipelineAnimTimer = null;

  // =========================================================================
  // 2. SAFE ESCAPING, FORMATTING & TOAST HELPERS
  // =========================================================================
  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatTimestamp(isoString) {
    if (!isoString) return '—';
    try {
      const date = new Date(isoString);
      return date.toLocaleString(undefined, {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    } catch {
      return isoString;
    }
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return '0 B';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  /**
   * Safely format inline Markdown tokens (bold, italic, inline code, and citation tags).
   * Expects already HTML-escaped input.
   */
  function formatInlineMarkdown(escapedText) {
    return escapedText
      // Inline code
      .replace(
        /`([^`]+)`/g,
        '<code class="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 font-mono text-[12px]">$1</code>'
      )
      // Bold text
      .replace(/\*\*([^*]+)\*\*/g, '<strong class="font-semibold text-slate-900">$1</strong>')
      // Italic note text (safe when inline code/filenames contain underscores like GEMINI_API_KEY)
      .replace(
        /(^|\s)_(?=\S)(.+?)(?<=\S)_(?=\s|$|[.,;:!?])/g,
        '$1<em class="text-slate-500 text-xs">$2</em>'
      )
      // Inline full citation tag like [university_research_policy.txt, Page 2]
      .replace(
        /\[([^\]\n]+,\s*Pages?\s+\d+[^\]\n]*)\]/gi,
        '<span class="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded-md bg-indigo-50 text-indigo-700 border border-indigo-200/80 text-[11px] font-medium align-baseline">$1</span>'
      )
      // Inline page citation tag like [Page 2] or [Pages 2-3]
      .replace(
        /\[(Pages?\s+\d+(?:\s*[-–,]\s*(?:Page\s*)?\d+)*)\]/gi,
        '<span class="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded-md bg-purple-50 text-purple-700 border border-purple-200/80 text-[11px] font-semibold align-baseline">$1</span>'
      );
  }

  /**
   * Safely format grounded assistant answers after strictly escaping HTML:
   * - Highlights inline citations `[filename, Page X]` as styled tags
   * - Renders `- ` bullet lines, `**bold**`, `_italic_`, and `` `code` ``
   */
  function formatAnswerHtml(rawAnswer) {
    const escaped = escapeHtml(rawAnswer);
    const lines = escaped.split('\n');
    const htmlParts = [];
    let inList = false;

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        if (inList) {
          htmlParts.push('</ul>');
          inList = false;
        }
        continue;
      }

      if (trimmed.startsWith('- ') || trimmed.startsWith('• ') || trimmed.startsWith('* ')) {
        if (!inList) {
          htmlParts.push('<ul class="list-disc pl-5 space-y-1.5 my-2 text-slate-700">');
          inList = true;
        }
        htmlParts.push(`<li class="leading-relaxed">${formatInlineMarkdown(trimmed.slice(2))}</li>`);
      } else {
        if (inList) {
          htmlParts.push('</ul>');
          inList = false;
        }
        htmlParts.push(
          `<p class="leading-relaxed text-slate-700 mb-2 last:mb-0">${formatInlineMarkdown(trimmed)}</p>`
        );
      }
    }

    if (inList) {
      htmlParts.push('</ul>');
    }
    return htmlParts.join('');
  }

  /**
   * Safely format full-document summary Markdown (headings, bullets, numbered lists,
   * bold/italic text, and styled `[Page X]` citation badges).
   */
  function formatSummaryMarkdownHtml(rawMarkdown) {
    const escaped = escapeHtml(rawMarkdown);
    const lines = escaped.split('\n');
    const htmlParts = [];
    let listTag = null; // 'ul' | 'ol' | null

    const closeList = () => {
      if (listTag) {
        htmlParts.push(`</${listTag}>`);
        listTag = null;
      }
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        closeList();
        continue;
      }

      if (trimmed.startsWith('### ')) {
        closeList();
        htmlParts.push(
          `<h4 class="text-xs sm:text-sm font-bold text-slate-800 mt-4 mb-1.5 flex items-center gap-1.5">${formatInlineMarkdown(
            trimmed.slice(4)
          )}</h4>`
        );
        continue;
      }

      if (trimmed.startsWith('## ')) {
        closeList();
        htmlParts.push(
          `<h3 class="text-sm sm:text-base font-bold text-slate-900 mt-5 first:mt-0 mb-2 pb-1.5 border-b border-slate-100">${formatInlineMarkdown(
            trimmed.slice(3)
          )}</h3>`
        );
        continue;
      }

      if (trimmed.startsWith('# ')) {
        closeList();
        htmlParts.push(
          `<h3 class="text-base font-bold text-slate-900 mt-4 first:mt-0 mb-2">${formatInlineMarkdown(
            trimmed.slice(2)
          )}</h3>`
        );
        continue;
      }

      if (trimmed.startsWith('- ') || trimmed.startsWith('• ') || trimmed.startsWith('* ')) {
        if (listTag !== 'ul') {
          closeList();
          htmlParts.push('<ul class="list-disc pl-5 space-y-1.5 my-2 text-slate-700">');
          listTag = 'ul';
        }
        htmlParts.push(
          `<li class="leading-relaxed text-xs sm:text-sm">${formatInlineMarkdown(trimmed.slice(2))}</li>`
        );
        continue;
      }

      const orderedMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (orderedMatch) {
        if (listTag !== 'ol') {
          closeList();
          htmlParts.push('<ol class="list-decimal pl-5 space-y-1.5 my-2 text-slate-700">');
          listTag = 'ol';
        }
        htmlParts.push(
          `<li class="leading-relaxed text-xs sm:text-sm">${formatInlineMarkdown(orderedMatch[1])}</li>`
        );
        continue;
      }

      closeList();
      htmlParts.push(
        `<p class="leading-relaxed text-xs sm:text-sm text-slate-700 mb-2.5 last:mb-0">${formatInlineMarkdown(
          trimmed
        )}</p>`
      );
    }

    closeList();
    return htmlParts.join('');
  }

  function highlightSearchTerms(text, search) {
    const safeText = escapeHtml(text);
    const term = (search || '').trim();
    if (!term) return safeText;
    const escapedRegex = escapeHtml(term).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`(${escapedRegex})`, 'gi');
    return safeText.replace(
      regex,
      '<mark class="bg-amber-200/80 text-slate-900 rounded px-0.5">$1</mark>'
    );
  }

  function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const palette = {
      success: 'bg-emerald-600 text-white border-emerald-700',
      error: 'bg-rose-600 text-white border-rose-700',
      warning: 'bg-amber-500 text-slate-950 border-amber-600',
      info: 'bg-slate-900 text-white border-slate-800',
    };

    const toast = document.createElement('div');
    toast.className = `pointer-events-auto px-4 py-3 rounded-xl border shadow-lg text-xs font-medium flex items-start justify-between gap-3 transition-all duration-200 opacity-0 translate-y-1 ${palette[type] || palette.info}`;
    toast.innerHTML = `
      <span class="leading-relaxed">${escapeHtml(message)}</span>
      <button type="button" class="opacity-80 hover:opacity-100 shrink-0 font-bold" aria-label="Dismiss">&times;</button>
    `;

    const dismiss = () => {
      toast.classList.add('opacity-0', 'translate-y-1');
      setTimeout(() => toast.remove(), 180);
    };
    toast.querySelector('button').addEventListener('click', dismiss);

    container.appendChild(toast);
    requestAnimationFrame(() => {
      toast.classList.remove('opacity-0', 'translate-y-1');
    });
    setTimeout(dismiss, 4500);
  }

  // =========================================================================
  // 3. API CLIENT
  // =========================================================================
  async function apiFetch(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get('content-type') || '';
    const payload = contentType.includes('application/json')
      ? await response.json()
      : await response.text();

    if (!response.ok) {
      const detail =
        typeof payload === 'object' && payload && payload.detail
          ? payload.detail
          : `Request failed (HTTP ${response.status})`;
      throw new Error(detail);
    }
    return payload;
  }

  // =========================================================================
  // 4. HEADER, PIPELINE TRACKER & DOCUMENT WORKSPACE
  // =========================================================================
  function renderHeaderStatus() {
    const health = state.health;
    if (!health) return;

    const badge = document.getElementById('mode-badge');
    const dot = document.getElementById('mode-dot');
    const label = document.getElementById('mode-label');
    const tooltip = document.getElementById('mode-tooltip');
    const counters = document.getElementById('header-counters');
    const maxSizeLabel = document.getElementById('max-file-size-label');

    const isGemini = health.mode === 'gemini';
    if (isGemini) {
      badge.className =
        'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border cursor-help bg-emerald-50 text-emerald-800 border-emerald-200';
      dot.className = 'w-2 h-2 rounded-full bg-emerald-500';
      label.textContent = 'Live: Gemini API';
      tooltip.innerHTML = `
        <p class="font-semibold text-emerald-300 mb-1">Live Gemini Mode Active</p>
        <p>Embeddings: <span class="font-mono text-white">${escapeHtml(health.embedding_model)}</span></p>
        <p>LLM: <span class="font-mono text-white">${escapeHtml(health.model)}</span></p>
      `;
    } else {
      badge.className =
        'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border cursor-help bg-amber-50 text-amber-800 border-amber-200';
      dot.className = 'w-2 h-2 rounded-full bg-amber-500';
      label.textContent = 'Demo Mode: Local TF-IDF';
      tooltip.innerHTML = `
        <p class="font-semibold text-amber-300 mb-1">Local Demo Mode (No API Key Required)</p>
        <p>Using pure-NumPy TF-IDF cosine retrieval &amp; local extractive citations. Add <span class="font-mono text-white">GEMINI_API_KEY</span> to <span class="font-mono text-white">.env</span> and restart to upgrade to Live Gemini Mode.</p>
      `;
    }

    const docCount = health.document_count ?? state.documents.length;
    const chunkCount = health.chunk_count ?? 0;
    counters.innerHTML = `
      <span>${docCount} ${docCount === 1 ? 'Doc' : 'Docs'}</span>
      <span class="text-slate-400">&bull;</span>
      <span>${chunkCount} ${chunkCount === 1 ? 'Chunk' : 'Chunks'}</span>
    `;

    if (maxSizeLabel && health.max_file_size_mb) {
      maxSizeLabel.textContent = String(health.max_file_size_mb);
    }
  }

  function setPipelineState(stepNumber, statusText, isError = false) {
    const pills = document.querySelectorAll('.pipeline-step');
    const textEl = document.getElementById('pipeline-status-text');

    pills.forEach((pill) => {
      const num = Number(pill.dataset.step);
      pill.classList.remove(
        'bg-white',
        'border-slate-200',
        'text-slate-500',
        'bg-indigo-600',
        'border-indigo-600',
        'text-white',
        'step-active',
        'bg-emerald-50',
        'border-emerald-300',
        'text-emerald-700',
        'bg-rose-50',
        'border-rose-300',
        'text-rose-700'
      );

      if (isError) {
        pill.classList.add('bg-rose-50', 'border-rose-300', 'text-rose-700');
      } else if (stepNumber === 0) {
        pill.classList.add('bg-white', 'border-slate-200', 'text-slate-500');
      } else if (stepNumber === 4 || num < stepNumber) {
        pill.classList.add('bg-emerald-50', 'border-emerald-300', 'text-emerald-700');
      } else if (num === stepNumber) {
        pill.classList.add('bg-indigo-600', 'border-indigo-600', 'text-white', 'step-active');
      } else {
        pill.classList.add('bg-white', 'border-slate-200', 'text-slate-500');
      }
    });

    if (textEl) {
      textEl.textContent = statusText;
      textEl.className = `text-[11px] mt-2 text-center truncate ${
        isError ? 'text-rose-600 font-medium' : stepNumber === 4 ? 'text-emerald-700 font-medium' : 'text-slate-500'
      }`;
    }
  }

  function startPipelineAnimation(actionText) {
    clearInterval(pipelineAnimTimer);
    let current = 1;
    const labels = {
      1: `${actionText}: Extracting text pages...`,
      2: `${actionText}: Splitting overlapping chunks...`,
      3: `${actionText}: Computing vector embeddings...`,
    };
    setPipelineState(1, labels[1]);
    pipelineAnimTimer = setInterval(() => {
      if (current < 3) {
        current += 1;
        setPipelineState(current, labels[current]);
      }
    }, 320);
  }

  function stopPipelineAnimation() {
    clearInterval(pipelineAnimTimer);
    pipelineAnimTimer = null;
  }

  function getActiveDocumentForSummary() {
    if (state.documents.length === 0) return null;
    const selectedDoc = state.documents.find((d) => state.selectedDocIds.has(d.doc_id));
    return selectedDoc || state.documents[0];
  }

  function renderQaWorkspaceHeader() {
    const header = document.getElementById('qa-workspace-header');
    const nameEl = document.getElementById('qa-active-doc-name');
    const pagesEl = document.getElementById('qa-active-doc-pages');
    if (!header) return;

    const activeDoc = getActiveDocumentForSummary();
    if (!activeDoc) {
      header.classList.add('hidden');
      return;
    }

    header.classList.remove('hidden');
    if (nameEl) {
      nameEl.textContent = activeDoc.filename;
      nameEl.title = activeDoc.filename;
    }
    if (pagesEl) {
      pagesEl.textContent = `${activeDoc.page_count} ${activeDoc.page_count === 1 ? 'page' : 'pages'}`;
    }
  }

  function updateScopeIndicators() {
    const total = state.documents.length;
    const selectedCount = state.selectedDocIds.size;

    const badge = document.getElementById('scope-count-badge');
    if (badge) {
      badge.textContent = `${selectedCount}/${total}`;
    }

    renderQaWorkspaceHeader();

    const scopePill = document.getElementById('composer-scope-pill');
    if (scopePill) {
      if (total === 0) {
        scopePill.textContent = 'Scope: No documents indexed';
        scopePill.className =
          'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-100 text-slate-500 font-medium';
      } else if (selectedCount === 0) {
        scopePill.textContent = 'Scope: Select at least 1 document';
        scopePill.className =
          'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-50 text-amber-700 font-medium';
      } else if (selectedCount === total) {
        scopePill.textContent = `Scope: All ${total} ${total === 1 ? 'Document' : 'Documents'}`;
        scopePill.className =
          'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-700 font-medium';
      } else {
        scopePill.textContent = `Scope: ${selectedCount} of ${total} Selected`;
        scopePill.className =
          'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-700 font-medium';
      }
    }
  }

  function renderDocumentList() {
    const listEl = document.getElementById('document-list');
    if (!listEl) return;

    updateScopeIndicators();

    if (state.documents.length === 0) {
      listEl.innerHTML = `
        <div class="text-center py-8 px-4 rounded-xl border border-dashed border-slate-200 bg-slate-50/70">
          <p class="text-xs font-semibold text-slate-600">No documents indexed yet</p>
          <p class="text-[11px] text-slate-400 mt-1 leading-relaxed">
            Upload a PDF, DOCX, or TXT file above—or click <strong>Load Sample Documents</strong> to try it instantly.
          </p>
        </div>
      `;
      return;
    }

    const typeBadgeClasses = {
      pdf: 'bg-rose-50 text-rose-700 border-rose-200',
      docx: 'bg-blue-50 text-blue-700 border-blue-200',
      txt: 'bg-slate-100 text-slate-700 border-slate-200',
    };

    listEl.innerHTML = state.documents
      .map((doc) => {
        const checked = state.selectedDocIds.has(doc.doc_id);
        const typeCls = typeBadgeClasses[doc.file_type] || typeBadgeClasses.txt;
        return `
          <div class="group rounded-xl border ${
            checked ? 'border-indigo-200 bg-indigo-50/20' : 'border-slate-200 bg-white'
          } p-3 transition hover:border-indigo-300">
            <div class="flex items-start gap-2.5">
              <input
                type="checkbox"
                data-doc-checkbox="${escapeHtml(doc.doc_id)}"
                ${checked ? 'checked' : ''}
                aria-label="Include ${escapeHtml(doc.filename)} in search scope"
                class="mt-0.5 h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 cursor-pointer shrink-0"
              />
              <div class="min-w-0 flex-1">
                <div class="flex items-center gap-1.5">
                  <span class="px-1.5 py-0.5 rounded text-[10px] font-bold uppercase border ${typeCls} shrink-0">
                    ${escapeHtml(doc.file_type)}
                  </span>
                  <p
                    title="${escapeHtml(doc.filename)}"
                    class="text-xs font-semibold text-slate-800 truncate"
                  >
                    ${escapeHtml(doc.filename)}
                  </p>
                </div>
                <div class="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-slate-500 mt-1.5">
                  <span>${doc.page_count} ${doc.page_count === 1 ? 'page' : 'pages'}</span>
                  <span>&bull;</span>
                  <span>${doc.chunk_count} chunks</span>
                  <span>&bull;</span>
                  <span>${formatBytes(doc.file_size_bytes)}</span>
                </div>
                <p class="text-[10px] text-slate-400 mt-1">${escapeHtml(formatTimestamp(doc.uploaded_at))}</p>
              </div>
            </div>

            <div class="flex items-center gap-1.5 mt-2.5 pt-2 border-t border-slate-100">
              <button
                type="button"
                data-summarize-doc="${escapeHtml(doc.doc_id)}"
                title="Summarize full document"
                class="flex-1 py-1 px-2 rounded-lg bg-purple-50 hover:bg-purple-100 text-purple-700 border border-purple-200/70 text-[11px] font-semibold transition flex items-center justify-center gap-1 whitespace-nowrap"
              >
                <svg class="w-3.5 h-3.5 shrink-0" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M5 3v4M3 5h4M6 17v4m-2-2h4m5-16l2.286 6.857L21 12l-5.714 2.143L13 21l-2.286-6.857L5 12l5.714-2.143L13 3z" />
                </svg>
                <span>Summarize</span>
              </button>
              <button
                type="button"
                data-inspect-doc="${escapeHtml(doc.doc_id)}"
                title="Inspect document chunks"
                class="flex-1 py-1 px-2 rounded-lg bg-slate-100 hover:bg-indigo-50 hover:text-indigo-700 text-slate-600 text-[11px] font-semibold transition flex items-center justify-center gap-1 whitespace-nowrap"
              >
                <svg class="w-3.5 h-3.5 shrink-0" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                  <path stroke-linecap="round" stroke-linejoin="round" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
                </svg>
                <span>Inspect Chunks</span>
              </button>
              <button
                type="button"
                data-delete-doc="${escapeHtml(doc.doc_id)}"
                title="Delete document"
                aria-label="Delete ${escapeHtml(doc.filename)}"
                class="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition shrink-0"
              >
                <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                </svg>
              </button>
            </div>
          </div>
        `;
      })
      .join('');
  }

  async function refreshWorkspace({ selectNewIds = [] } = {}) {
    try {
      const [health, docs] = await Promise.all([
        apiFetch('/api/health'),
        apiFetch('/api/documents'),
      ]);
      const previousIds = new Set(state.documents.map((d) => d.doc_id));
      state.health = health;
      state.documents = docs;

      // Preserve existing user checkbox selections; auto-check newly uploaded docs
      const validIds = new Set(docs.map((d) => d.doc_id));
      for (const existing of Array.from(state.selectedDocIds)) {
        if (!validIds.has(existing)) {
          state.selectedDocIds.delete(existing);
        }
      }
      for (const doc of docs) {
        if (!previousIds.has(doc.doc_id) || selectNewIds.includes(doc.doc_id)) {
          state.selectedDocIds.add(doc.doc_id);
        }
      }

      renderHeaderStatus();
      renderDocumentList();
      syncChunkExplorerDropdown();
      if (state.activeTab === 'audit') {
        await loadAuditLogs();
      }
    } catch (err) {
      showToast(`Failed to refresh workspace: ${err.message}`, 'error');
    }
  }

  async function handleFileUpload(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || state.isUploading) return;

    state.isUploading = true;
    startPipelineAnimation(`Uploading ${files.length} file${files.length > 1 ? 's' : ''}`);

    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file);
    }

    try {
      const result = await apiFetch('/api/documents/upload', {
        method: 'POST',
        body: formData,
      });
      stopPipelineAnimation();

      const docs = result.documents || [];
      const timings = result.pipeline_timings || {};
      const totalChunks = docs.reduce((acc, d) => acc + (d.chunk_count || 0), 0);

      setPipelineState(
        4,
        `Extracted ${timings.extract_ms || 0}ms • ${totalChunks} chunks indexed (${timings.total_ms || 0}ms)`
      );

      await refreshWorkspace({ selectNewIds: docs.map((d) => d.doc_id) });

      if (docs.length > 0) {
        showToast(
          `Indexed ${docs.length} document${docs.length > 1 ? 's' : ''} (${totalChunks} chunks).`,
          'success'
        );
      }
      if (result.warning) {
        showToast(result.warning, 'warning');
      }
      if (result.errors && result.errors.length > 0) {
        showToast(result.errors.join(' '), 'error');
      }
    } catch (err) {
      stopPipelineAnimation();
      setPipelineState(0, err.message, true);
      showToast(err.message, 'error');
    } finally {
      state.isUploading = false;
      const input = document.getElementById('file-input');
      if (input) input.value = '';
    }
  }

  async function handleLoadSamples() {
    if (state.isUploading) return;
    const btn = document.getElementById('load-samples-btn');
    const label = document.getElementById('load-samples-label');

    state.isUploading = true;
    if (btn) btn.disabled = true;
    if (label) label.textContent = 'Loading Samples...';
    startPipelineAnimation('Sample docs');

    try {
      const result = await apiFetch('/api/documents/load-samples', { method: 'POST' });
      stopPipelineAnimation();

      const docs = result.documents || [];
      const skipped = result.skipped || [];
      const timings = result.pipeline_timings || {};

      if (docs.length > 0) {
        const totalChunks = docs.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
        setPipelineState(
          4,
          `Extracted ${timings.extract_ms || 0}ms • ${totalChunks} chunks indexed`
        );
        await refreshWorkspace({ selectNewIds: docs.map((d) => d.doc_id) });
        showToast(
          `Loaded ${docs.length} sample document${docs.length > 1 ? 's' : ''} (${totalChunks} chunks).`,
          'success'
        );
      } else if (skipped.length > 0) {
        setPipelineState(4, 'Sample documents already indexed and ready');
        await refreshWorkspace();
        showToast('Sample documents are already loaded in your workspace.', 'info');
      }

      if (result.warning) {
        showToast(result.warning, 'warning');
      }
    } catch (err) {
      stopPipelineAnimation();
      setPipelineState(0, err.message, true);
      showToast(err.message, 'error');
    } finally {
      state.isUploading = false;
      if (btn) btn.disabled = false;
      if (label) label.textContent = 'Load Sample Documents';
    }
  }

  function openDeleteModal(docId) {
    const doc = state.documents.find((d) => d.doc_id === docId);
    if (!doc) return;
    state.pendingDeleteDoc = doc;

    const modal = document.getElementById('delete-modal');
    const msg = document.getElementById('delete-modal-message');
    if (msg) {
      msg.innerHTML = `This will permanently remove <strong>${escapeHtml(doc.filename)}</strong> and its <strong>${doc.chunk_count}</strong> indexed chunks from the local vector store. This action is logged in the Audit Trail.`;
    }
    if (modal) {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }
  }

  function closeDeleteModal() {
    state.pendingDeleteDoc = null;
    const modal = document.getElementById('delete-modal');
    if (modal) {
      modal.classList.add('hidden');
      modal.classList.remove('flex');
    }
  }

  async function confirmDeleteDocument() {
    const doc = state.pendingDeleteDoc;
    if (!doc) return;

    const btn = document.getElementById('delete-confirm-btn');
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Deleting...';
    }

    try {
      await apiFetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: 'DELETE' });
      state.selectedDocIds.delete(doc.doc_id);
      if (state.explorerDocId === doc.doc_id) {
        state.explorerDocId = '';
        state.explorerData = null;
      }
      if (state.summaryDoc && state.summaryDoc.doc_id === doc.doc_id) {
        closeSummaryModal();
      }
      closeDeleteModal();
      await refreshWorkspace();
      if (state.activeTab === 'chunks') {
        await loadExplorerChunks();
      }
      showToast(`Deleted "${doc.filename}" and updated vector index.`, 'success');
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, 'error');
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = 'Delete Permanently';
      }
    }
  }

  // =========================================================================
  // 5. TAB 1: ASK QUESTIONS (Q&A CHAT + CITATION HIGHLIGHTING)
  // =========================================================================
  function renderChatFeed() {
    const container = document.getElementById('chat-container');
    if (!container) return;

    if (state.messages.length === 0) {
      container.innerHTML = `
        <div class="pt-4 sm:pt-8 space-y-6">
          <div class="bg-white rounded-2xl border border-slate-200 p-6 sm:p-8 shadow-sm">
            <div class="max-w-2xl">
              <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-700 text-xs font-semibold mb-3">
                Transparent RAG Pipeline
              </span>
              <h2 class="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">
                Ask questions with verifiable citations
              </h2>
              <p class="text-sm text-slate-600 mt-2 leading-relaxed">
                Every answer is grounded strictly in your uploaded documents, backed by inspectable source passages, similarity scores, and an exportable audit log.
              </p>
            </div>

            <!-- 3-Step Pipeline Summary -->
            <div class="grid sm:grid-cols-3 gap-3 mt-6">
              <div class="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5">
                <div class="text-xs font-bold text-indigo-600 mb-1">1. Extract &amp; Chunk</div>
                <p class="text-xs text-slate-600 leading-relaxed">
                  PDFs, DOCX, and TXT files are split into overlapping, page-numbered passages.
                </p>
              </div>
              <div class="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5">
                <div class="text-xs font-bold text-indigo-600 mb-1">2. Vector Retrieval</div>
                <p class="text-xs text-slate-600 leading-relaxed">
                  Cosine similarity ranks the most relevant passages across your selected scope.
                </p>
              </div>
              <div class="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5">
                <div class="text-xs font-bold text-indigo-600 mb-1">3. Grounded &amp; Audited</div>
                <p class="text-xs text-slate-600 leading-relaxed">
                  Answers cite exact pages or refuse when evidence is missing—logged automatically.
                </p>
              </div>
            </div>
          </div>

          <!-- Starter Question Chips -->
          <div class="space-y-3">
            <div class="flex items-center justify-between">
              <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Try a starter question (works with Sample Documents)
              </h3>
            </div>
            <div class="grid sm:grid-cols-2 gap-2.5">
              ${STARTER_QUESTIONS.map(
                (q) => `
                  <button
                    type="button"
                    data-starter-question="${escapeHtml(q.text)}"
                    class="text-left p-3.5 rounded-xl bg-white border ${
                      q.guardrail
                        ? 'border-amber-200 hover:border-amber-400 hover:bg-amber-50/40'
                        : 'border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/30'
                    } transition shadow-sm group"
                  >
                    <div class="flex items-center justify-between gap-2 mb-1">
                      <span class="text-[10px] font-bold uppercase tracking-wide px-2 py-0.5 rounded-full ${
                        q.guardrail
                          ? 'bg-amber-100 text-amber-800'
                          : 'bg-indigo-50 text-indigo-700'
                      }">
                        ${escapeHtml(q.tag)}
                      </span>
                      <span class="text-slate-300 group-hover:text-indigo-500 transition text-xs">&rarr;</span>
                    </div>
                    <p class="text-xs sm:text-sm font-medium text-slate-800 leading-snug">
                      ${escapeHtml(q.text)}
                    </p>
                  </button>
                `
              ).join('')}
            </div>
          </div>
        </div>
      `;
      return;
    }

    container.innerHTML = state.messages
      .map((msg) => {
        if (msg.role === 'user') {
          return `
            <div class="flex justify-end">
              <div class="max-w-2xl bg-indigo-600 text-white rounded-2xl rounded-br-md px-4 py-3 shadow-sm">
                <p class="text-sm leading-relaxed whitespace-pre-wrap">${escapeHtml(msg.question)}</p>
                <div class="mt-2 flex items-center justify-end gap-2 text-[11px] text-indigo-100/90">
                  <span class="px-2 py-0.5 rounded-full bg-indigo-500/70">
                    ${escapeHtml(msg.scopeLabel)}
                  </span>
                </div>
              </div>
            </div>
          `;
        }

        if (msg.loading) {
          return `
            <div class="flex justify-start">
              <div class="w-full max-w-3xl bg-white border border-slate-200 rounded-2xl rounded-bl-md p-5 shadow-sm">
                <div class="flex items-center gap-3 text-xs font-medium text-slate-600">
                  <span class="w-4 h-4 rounded-full border-2 border-indigo-600 border-t-transparent animate-spin"></span>
                  <span>Searching passages and generating grounded answer...</span>
                </div>
              </div>
            </div>
          `;
        }

        const isGrounded = Boolean(msg.grounded);
        const statusBadge = isGrounded
          ? `<span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
               <span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>Grounded Answer
             </span>`
          : `<span class="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-50 text-amber-800 border border-amber-200">
               <span class="w-1.5 h-1.5 rounded-full bg-amber-500"></span>Not Found in Documents
             </span>`;

        const modePill =
          msg.mode === 'gemini'
            ? '<span class="px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-600">Gemini API</span>'
            : '<span class="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-50 text-amber-700">Local TF-IDF</span>';

        const warningBanner = msg.warning
          ? `<div class="mt-3 p-2.5 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900">
               <strong>Notice:</strong> ${escapeHtml(msg.warning)}
             </div>`
          : '';

        const citations = msg.citations || [];
        const chunks = msg.retrieved_chunks || [];

        const citationsHtml =
          citations.length > 0
            ? `
              <div class="mt-4 pt-3 border-t border-slate-100">
                <p class="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Verified Citations (click to inspect passage)
                </p>
                <div class="flex flex-wrap gap-1.5">
                  ${citations
                    .map((cit) => {
                      const pct = Math.round((cit.score || 0) * 100);
                      return `
                        <button
                          type="button"
                          data-citation-msg="${escapeHtml(msg.id)}"
                          data-citation-chunk="${escapeHtml(cit.chunk_id)}"
                          title="Inspect ${escapeHtml(cit.chunk_id)}"
                          class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-indigo-50 hover:bg-indigo-100 text-indigo-700 border border-indigo-200/80 text-xs font-medium transition cursor-pointer"
                        >
                          <svg class="w-3.5 h-3.5 shrink-0" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                          </svg>
                          <span class="truncate max-w-[200px]">${escapeHtml(cit.filename)}</span>
                          <span class="text-indigo-400">&bull;</span>
                          <span>Page ${cit.page}</span>
                          <span class="text-indigo-400">&bull;</span>
                          <span class="font-semibold">${pct}%</span>
                        </button>
                      `;
                    })
                    .join('')}
                </div>
              </div>
            `
            : '';

        const accordionOpen = Boolean(msg.passagesExpanded);
        const passagesHtml =
          chunks.length > 0
            ? `
              <div class="mt-3 pt-3 border-t border-slate-100">
                <button
                  type="button"
                  data-toggle-passages="${escapeHtml(msg.id)}"
                  aria-expanded="${accordionOpen ? 'true' : 'false'}"
                  class="w-full flex items-center justify-between text-xs font-semibold text-slate-600 hover:text-indigo-700 py-1 transition"
                >
                  <span class="flex items-center gap-1.5">
                    <svg class="w-4 h-4 transition-transform ${accordionOpen ? 'rotate-90' : ''}" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                      <path stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7" />
                    </svg>
                    <span>Inspect Retrieved Passages (${chunks.length})</span>
                  </span>
                  <span class="text-[11px] font-normal text-slate-400">
                    ${accordionOpen ? 'Hide evidence' : 'Show verbatim quotes & scores'}
                  </span>
                </button>

                <div
                  id="passages-panel-${escapeHtml(msg.id)}"
                  class="${accordionOpen ? 'mt-3 space-y-2.5' : 'hidden mt-3 space-y-2.5'}"
                >
                  ${chunks
                    .map((chunk, idx) => {
                      const pct = Math.round((chunk.score || 0) * 100);
                      const barColor =
                        pct >= 50 ? 'bg-emerald-500' : pct >= 20 ? 'bg-indigo-500' : 'bg-amber-500';
                      return `
                        <div
                          id="chunk-card-${escapeHtml(msg.id)}-${escapeHtml(chunk.chunk_id)}"
                          class="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 transition"
                        >
                          <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
                            <div class="flex flex-wrap items-center gap-1.5 text-xs">
                              <span class="font-bold text-slate-700">#${idx + 1}</span>
                              <span class="font-semibold text-slate-800">${escapeHtml(chunk.filename)}</span>
                              <span class="px-1.5 py-0.5 rounded bg-white border border-slate-200 text-[11px] font-medium text-slate-600">
                                Page ${chunk.page}
                              </span>
                              <span class="font-mono text-[11px] text-slate-400">
                                ${escapeHtml(chunk.chunk_id)}
                              </span>
                            </div>
                            <div class="flex items-center gap-2">
                              <div class="w-20 h-1.5 rounded-full bg-slate-200 overflow-hidden">
                                <div class="h-full rounded-full ${barColor}" style="width: ${Math.max(4, pct)}%"></div>
                              </div>
                              <span class="text-xs font-semibold text-slate-700 tabular-nums">${pct}%</span>
                            </div>
                          </div>
                          <p class="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap bg-white rounded-lg border border-slate-200/70 p-3 font-sans">
                            ${escapeHtml(chunk.text)}
                          </p>
                        </div>
                      `;
                    })
                    .join('')}
                </div>
              </div>
            `
            : '';

        return `
          <div class="flex justify-start">
            <article class="w-full max-w-3xl bg-white border border-slate-200 rounded-2xl rounded-bl-md p-5 shadow-sm">
              <!-- Card Header -->
              <div class="flex flex-wrap items-center justify-between gap-2 pb-3 mb-3 border-b border-slate-100">
                <div class="flex flex-wrap items-center gap-2">
                  ${statusBadge}
                  ${modePill}
                  <span class="text-[11px] text-slate-400 font-mono">${msg.latency_ms}ms</span>
                </div>
                <button
                  type="button"
                  data-copy-answer="${escapeHtml(msg.id)}"
                  class="px-2.5 py-1 rounded-lg border border-slate-200 hover:bg-slate-50 text-slate-600 text-xs font-medium transition flex items-center gap-1"
                >
                  <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
                  </svg>
                  <span>Copy Answer</span>
                </button>
              </div>

              <!-- Formatted Answer -->
              <div class="text-sm">
                ${formatAnswerHtml(msg.answer)}
              </div>

              ${warningBanner}
              ${citationsHtml}
              ${passagesHtml}
            </article>
          </div>
        `;
      })
      .join('');

    const feed = document.getElementById('chat-feed');
    if (feed) {
      feed.scrollTop = feed.scrollHeight;
    }
  }

  async function submitQuestion(rawQuestion) {
    const question = (rawQuestion || '').trim();
    if (question.length < 2 || state.isQuerying) return;

    if (state.documents.length === 0) {
      showToast('Load Sample Documents or upload a file before asking a question.', 'warning');
      return;
    }

    if (state.selectedDocIds.size === 0) {
      showToast('Select at least one document in the Search Scope sidebar.', 'warning');
      return;
    }

    const topK = Number(document.getElementById('top-k-select')?.value || 4);
    const allSelected = state.selectedDocIds.size === state.documents.length;
    const docIdsPayload = allSelected ? null : Array.from(state.selectedDocIds);
    const scopeLabel = allSelected
      ? `All ${state.documents.length} ${state.documents.length === 1 ? 'Document' : 'Documents'}`
      : `${state.selectedDocIds.size} Selected ${state.selectedDocIds.size === 1 ? 'Doc' : 'Docs'}`;

    const userMsgId = `u_${Date.now()}`;
    const assistantMsgId = `a_${Date.now() + 1}`;

    state.messages.push({
      id: userMsgId,
      role: 'user',
      question,
      scopeLabel,
    });
    state.messages.push({
      id: assistantMsgId,
      role: 'assistant',
      loading: true,
    });

    const inputEl = document.getElementById('question-input');
    const sendBtn = document.getElementById('send-question-btn');
    if (inputEl) {
      inputEl.value = '';
      inputEl.style.height = 'auto';
    }
    state.isQuerying = true;
    if (sendBtn) sendBtn.disabled = true;

    renderChatFeed();

    try {
      const response = await apiFetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          top_k: topK,
          doc_ids: docIdsPayload,
        }),
      });

      const idx = state.messages.findIndex((m) => m.id === assistantMsgId);
      if (idx !== -1) {
        state.messages[idx] = {
          id: assistantMsgId,
          role: 'assistant',
          loading: false,
          passagesExpanded: false,
          ...response,
        };
      }

      if (response.warning) {
        showToast(response.warning, 'warning');
      }

      // Refresh header health stats & mode in case of fallback
      await refreshWorkspace();
    } catch (err) {
      state.messages = state.messages.filter((m) => m.id !== assistantMsgId);
      showToast(err.message, 'error');
    } finally {
      state.isQuerying = false;
      if (sendBtn) sendBtn.disabled = false;
      renderChatFeed();
    }
  }

  function highlightCitedPassage(msgId, chunkId) {
    const msg = state.messages.find((m) => m.id === msgId);
    if (!msg) return;

    if (!msg.passagesExpanded) {
      msg.passagesExpanded = true;
      renderChatFeed();
    }

    // Wait a tick for DOM expansion before scrolling & flashing
    requestAnimationFrame(() => {
      const card = document.getElementById(`chunk-card-${msgId}-${chunkId}`);
      if (!card) return;
      card.scrollIntoView({ behavior: 'smooth', block: 'center' });
      card.classList.remove('chunk-highlight-flash');
      void card.offsetWidth; // trigger reflow so repeated clicks re-animate
      card.classList.add('chunk-highlight-flash');
    });
  }

  // =========================================================================
  // 6. TAB 2: CHUNK EXPLORER
  // =========================================================================
  function syncChunkExplorerDropdown() {
    const select = document.getElementById('chunk-doc-select');
    if (!select) return;

    const currentValid = state.documents.some((d) => d.doc_id === state.explorerDocId);
    if (!currentValid) {
      state.explorerDocId = state.documents.length > 0 ? state.documents[0].doc_id : '';
    }

    if (state.documents.length === 0) {
      select.innerHTML = '<option value="">No documents available</option>';
      state.explorerData = null;
      renderChunkExplorer();
      return;
    }

    select.innerHTML = state.documents
      .map(
        (doc) =>
          `<option value="${escapeHtml(doc.doc_id)}" ${
            doc.doc_id === state.explorerDocId ? 'selected' : ''
          }>${escapeHtml(doc.filename)} (${doc.chunk_count} chunks)</option>`
      )
      .join('');
  }

  async function loadExplorerChunks() {
    syncChunkExplorerDropdown();
    if (!state.explorerDocId) {
      state.explorerData = null;
      renderChunkExplorer();
      return;
    }

    const params = new URLSearchParams();
    if (state.explorerSearch.trim()) {
      params.set('search', state.explorerSearch.trim());
    }
    const qs = params.toString() ? `?${params.toString()}` : '';

    try {
      state.explorerData = await apiFetch(
        `/api/documents/${encodeURIComponent(state.explorerDocId)}/chunks${qs}`
      );
      renderChunkExplorer();
    } catch (err) {
      showToast(`Failed to load chunks: ${err.message}`, 'error');
    }
  }

  function renderChunkExplorer() {
    const statsBar = document.getElementById('chunk-stats-bar');
    const container = document.getElementById('chunk-list-container');
    if (!container || !statsBar) return;

    if (!state.explorerData || !state.explorerData.document) {
      statsBar.innerHTML = `
        <span class="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200">0 Chunks</span>
        <span class="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200">0 Avg Chars</span>
        <span class="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200">0 Pages</span>
      `;
      container.innerHTML = `
        <div class="bg-white rounded-2xl border border-slate-200 p-10 text-center">
          <p class="text-sm font-semibold text-slate-700">No document selected for inspection</p>
          <p class="text-xs text-slate-500 mt-1">
            Upload a document or click <strong>Load Sample Documents</strong> in the sidebar to inspect exact chunk boundaries and overlap.
          </p>
        </div>
      `;
      return;
    }

    const doc = state.explorerData.document;
    const chunks = state.explorerData.chunks || [];
    const avgChars =
      chunks.length > 0
        ? Math.round(chunks.reduce((sum, c) => sum + c.char_count, 0) / chunks.length)
        : 0;

    statsBar.innerHTML = `
      <span class="px-2.5 py-1 rounded-lg bg-indigo-50 text-indigo-700 border border-indigo-200/70">
        ${chunks.length} ${chunks.length === 1 ? 'Chunk' : 'Chunks'}
      </span>
      <span class="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200">
        ${avgChars} Avg Chars/Chunk
      </span>
      <span class="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200">
        ${doc.page_count} ${doc.page_count === 1 ? 'Page' : 'Pages'}
      </span>
    `;

    if (chunks.length === 0) {
      container.innerHTML = `
        <div class="bg-white rounded-2xl border border-slate-200 p-8 text-center">
          <p class="text-sm font-semibold text-slate-700">No matching chunks found</p>
          <p class="text-xs text-slate-500 mt-1">Try clearing or broadening your keyword filter.</p>
        </div>
      `;
      return;
    }

    container.innerHTML = chunks
      .map(
        (chunk) => `
          <div class="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div class="px-4 py-2.5 bg-slate-50 border-b border-slate-200/80 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div class="flex flex-wrap items-center gap-2">
                <span class="px-2 py-0.5 rounded-md bg-indigo-600 text-white font-semibold">
                  Chunk #${chunk.chunk_index}
                </span>
                <span class="px-2 py-0.5 rounded-md bg-white border border-slate-200 text-slate-700 font-medium">
                  Page ${chunk.page}
                </span>
                <span class="font-mono text-[11px] text-slate-500">${escapeHtml(chunk.chunk_id)}</span>
              </div>
              <div class="text-[11px] text-slate-500 font-medium">
                ${chunk.char_count} chars &bull; ${chunk.word_count} words
              </div>
            </div>
            <div class="p-4">
              <pre class="text-xs sm:text-[13px] text-slate-700 whitespace-pre-wrap font-mono leading-relaxed bg-slate-50/70 rounded-lg p-3.5 border border-slate-100">${highlightSearchTerms(
                chunk.text,
                state.explorerSearch
              )}</pre>
            </div>
          </div>
        `
      )
      .join('');
  }

  // =========================================================================
  // 7. TAB 3: AUDIT TRAIL & DETAILS MODAL
  // =========================================================================
  async function loadAuditLogs() {
    try {
      const params = new URLSearchParams({ limit: '100' });
      if (state.auditFilter && state.auditFilter !== 'ALL') {
        params.set('event_type', state.auditFilter);
      }
      const data = await apiFetch(`/api/audit-logs?${params.toString()}`);
      state.auditEvents = data.events || [];
      state.auditStats = data.stats || {};
      renderAuditTrail();
    } catch (err) {
      showToast(`Failed to load audit logs: ${err.message}`, 'error');
    }
  }

  function renderAuditTrail() {
    const stats = state.auditStats || {};
    const docCount = state.health?.document_count ?? state.documents.length;

    const kpiDocs = document.getElementById('kpi-docs');
    const kpiQueries = document.getElementById('kpi-queries');
    const kpiGrounded = document.getElementById('kpi-grounded-rate');
    const kpiLatency = document.getElementById('kpi-latency');

    if (kpiDocs) kpiDocs.textContent = String(docCount);
    if (kpiQueries) kpiQueries.textContent = String(stats.total_queries ?? 0);
    if (kpiGrounded) kpiGrounded.textContent = `${stats.grounded_rate_pct ?? 0}%`;
    if (kpiLatency) kpiLatency.textContent = `${stats.avg_latency_ms ?? 0} ms`;

    const tbody = document.getElementById('audit-table-body');
    if (!tbody) return;

    if (state.auditEvents.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="5" class="py-10 text-center text-slate-500">
            No audit events recorded for this filter yet.
          </td>
        </tr>
      `;
      return;
    }

    const eventBadgeStyles = {
      QUERY: 'bg-indigo-50 text-indigo-700 border-indigo-200',
      SUMMARY: 'bg-purple-50 text-purple-700 border-purple-200',
      UPLOAD: 'bg-emerald-50 text-emerald-700 border-emerald-200',
      SAMPLE_LOAD: 'bg-sky-50 text-sky-700 border-sky-200',
      DELETE: 'bg-rose-50 text-rose-700 border-rose-200',
    };

    tbody.innerHTML = state.auditEvents
      .map((ev) => {
        const badgeCls = eventBadgeStyles[ev.event_type] || 'bg-slate-100 text-slate-700 border-slate-200';
        const statusCls =
          ev.status === 'SUCCESS'
            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
            : 'bg-rose-50 text-rose-700 border-rose-200';

        return `
          <tr class="hover:bg-slate-50/80 transition">
            <td class="py-3 px-4 font-mono text-[11px] text-slate-500 whitespace-nowrap">
              ${escapeHtml(formatTimestamp(ev.timestamp))}
            </td>
            <td class="py-3 px-4 whitespace-nowrap">
              <span class="px-2 py-0.5 rounded-md text-[10px] font-bold border ${badgeCls}">
                ${escapeHtml(ev.event_type)}
              </span>
            </td>
            <td class="py-3 px-4 text-slate-800 max-w-md truncate" title="${escapeHtml(ev.summary)}">
              ${escapeHtml(ev.summary)}
            </td>
            <td class="py-3 px-4 whitespace-nowrap">
              <span class="px-2 py-0.5 rounded-full text-[10px] font-semibold border ${statusCls}">
                ${escapeHtml(ev.status)}
              </span>
            </td>
            <td class="py-3 px-4 text-right whitespace-nowrap">
              <button
                type="button"
                data-view-audit="${escapeHtml(ev.event_id)}"
                class="px-2.5 py-1 rounded-lg border border-slate-200 hover:border-indigo-300 hover:text-indigo-700 text-slate-600 font-semibold transition"
              >
                View Details
              </button>
            </td>
          </tr>
        `;
      })
      .join('');
  }

  function openAuditModal(eventId) {
    const ev = state.auditEvents.find((item) => item.event_id === eventId);
    if (!ev) return;

    const modal = document.getElementById('audit-modal');
    const subtitle = document.getElementById('audit-modal-subtitle');
    const body = document.getElementById('audit-modal-body');

    state.activeModalJson = JSON.stringify(ev, null, 2);
    if (subtitle) {
      subtitle.textContent = `${ev.event_id} • ${ev.event_type} • ${ev.timestamp}`;
    }

    let summaryBlock = '';
    if (ev.event_type === 'QUERY' && ev.details) {
      const d = ev.details;
      const retrievedList = (d.retrieved_chunks || [])
        .map(
          (c) =>
            `<li class="font-mono text-[11px] text-slate-600">${escapeHtml(c.chunk_id)} &mdash; ${escapeHtml(
              c.filename
            )} (Page ${c.page}, score: ${Math.round((c.score || 0) * 100)}%)</li>`
        )
        .join('');

      summaryBlock = `
        <div class="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-2.5">
          <div>
            <span class="text-[10px] font-bold uppercase text-slate-400">Question</span>
            <p class="text-sm font-semibold text-slate-900 mt-0.5">${escapeHtml(d.question || '')}</p>
          </div>
          <div class="flex flex-wrap gap-2 text-[11px]">
            <span class="px-2 py-0.5 rounded-full font-semibold ${
              d.grounded ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-800'
            }">
              ${d.grounded ? 'Grounded' : 'Not Found / Guardrail'}
            </span>
            <span class="px-2 py-0.5 rounded-full bg-slate-200 text-slate-700 font-medium">
              Mode: ${escapeHtml(d.mode || 'demo')}
            </span>
            <span class="px-2 py-0.5 rounded-full bg-slate-200 text-slate-700 font-mono">
              Latency: ${d.latency_ms ?? 0}ms
            </span>
          </div>
          <div>
            <span class="text-[10px] font-bold uppercase text-slate-400">Answer</span>
            <p class="text-xs text-slate-700 mt-0.5 whitespace-pre-wrap leading-relaxed">${escapeHtml(
              d.answer || d.answer_preview || ''
            )}</p>
          </div>
          ${
            retrievedList
              ? `<div>
                   <span class="text-[10px] font-bold uppercase text-slate-400">Retrieved Chunks &amp; Scores</span>
                   <ul class="list-disc pl-4 mt-1 space-y-0.5">${retrievedList}</ul>
                 </div>`
              : ''
          }
        </div>
      `;
    } else if (ev.event_type === 'SUMMARY' && ev.details) {
      const d = ev.details;
      summaryBlock = `
        <div class="rounded-xl bg-purple-50/50 border border-purple-200/80 p-4 space-y-2.5">
          <div>
            <span class="text-[10px] font-bold uppercase text-purple-500">Summarized Document</span>
            <p class="text-sm font-semibold text-slate-900 mt-0.5">${escapeHtml(d.filename || '')}</p>
          </div>
          <div class="flex flex-wrap gap-2 text-[11px]">
            <span class="px-2 py-0.5 rounded-full bg-purple-100 text-purple-800 font-semibold capitalize">
              Style: ${escapeHtml(d.style || 'detailed')}
            </span>
            <span class="px-2 py-0.5 rounded-full bg-slate-200 text-slate-700 font-medium">
              ${d.page_count ?? 1} ${(d.page_count ?? 1) === 1 ? 'Page' : 'Pages'}
            </span>
            <span class="px-2 py-0.5 rounded-full bg-slate-200 text-slate-700 font-medium">
              Mode: ${escapeHtml(d.mode || 'demo')}
            </span>
            <span class="px-2 py-0.5 rounded-full font-semibold ${
              d.cached ? 'bg-emerald-100 text-emerald-800' : 'bg-indigo-100 text-indigo-800'
            }">
              ${d.cached ? 'Cache Hit' : 'Freshly Generated'}
            </span>
            <span class="px-2 py-0.5 rounded-full bg-slate-200 text-slate-700 font-mono">
              Latency: ${d.latency_ms ?? 0}ms
            </span>
          </div>
        </div>
      `;
    }

    if (body) {
      body.innerHTML = `
        ${summaryBlock}
        <div>
          <span class="text-[10px] font-bold uppercase tracking-wider text-slate-400">Raw Auditable JSON Payload</span>
          <pre class="mt-1.5 p-3.5 rounded-xl bg-slate-900 text-slate-100 font-mono text-[11px] overflow-x-auto leading-relaxed">${escapeHtml(
            state.activeModalJson
          )}</pre>
        </div>
      `;
    }

    if (modal) {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }
  }

  function closeAuditModal() {
    const modal = document.getElementById('audit-modal');
    if (modal) {
      modal.classList.add('hidden');
      modal.classList.remove('flex');
    }
  }

  // =========================================================================
  // 7B. COMPLETE DOCUMENT SUMMARY MODAL
  // =========================================================================
  function updateSummaryStylePills(activeStyle) {
    document.querySelectorAll('.summary-style-btn').forEach((btn) => {
      const isActive = btn.dataset.summaryStyle === activeStyle;
      btn.className = isActive
        ? 'summary-style-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-purple-600 text-white shadow-sm transition'
        : 'summary-style-btn px-3 py-1.5 rounded-lg text-xs font-semibold text-slate-600 hover:text-slate-900 hover:bg-slate-100 transition';
    });
  }

  function setSummaryModalModeBadge(mode) {
    const modeBadge = document.getElementById('summary-modal-mode');
    if (!modeBadge) return;
    if (mode === 'gemini') {
      modeBadge.textContent = 'Gemini';
      modeBadge.className =
        'inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200';
    } else {
      modeBadge.textContent = 'Demo Mode';
      modeBadge.className =
        'inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-50 text-amber-800 border border-amber-200';
    }
  }

  function setSummaryFooterEnabled(enabled) {
    const copyBtn = document.getElementById('summary-copy-btn');
    const downloadBtn = document.getElementById('summary-download-btn');
    if (copyBtn) copyBtn.disabled = !enabled;
    if (downloadBtn) downloadBtn.disabled = !enabled;
  }

  function formatLatencyText(latencyMs, cached) {
    if (cached) {
      return `Loaded from cache (${latencyMs}ms)`;
    }
    if (latencyMs >= 1000) {
      return `Generated in ${(latencyMs / 1000).toFixed(1)}s`;
    }
    return `Generated in ${latencyMs}ms`;
  }

  function showSummaryModalView(viewName) {
    const loadingEl = document.getElementById('summary-loading-state');
    const errorEl = document.getElementById('summary-error-state');
    const contentEl = document.getElementById('summary-content-state');

    loadingEl?.classList.toggle('hidden', viewName !== 'loading');
    errorEl?.classList.toggle('hidden', viewName !== 'error');
    contentEl?.classList.toggle('hidden', viewName !== 'content');
  }

  function renderSummaryContent(data) {
    const pagesEl = document.getElementById('summary-modal-pages');
    const highlightsBox = document.getElementById('summary-highlights-box');
    const highlightsList = document.getElementById('summary-highlights-list');
    const bodyEl = document.getElementById('summary-markdown-body');
    const latencyEl = document.getElementById('summary-latency-label');

    if (pagesEl) {
      pagesEl.textContent = `${data.page_count} ${data.page_count === 1 ? 'Page' : 'Pages'}`;
    }
    setSummaryModalModeBadge(data.mode);

    const highlights = Array.isArray(data.key_highlights) ? data.key_highlights : [];
    if (highlightsBox && highlightsList) {
      if (highlights.length > 0) {
        highlightsBox.classList.remove('hidden');
        highlightsList.innerHTML = highlights
          .map(
            (item) => `
              <li class="flex items-start gap-2 leading-relaxed">
                <span class="w-1.5 h-1.5 rounded-full bg-purple-500 mt-1.5 shrink-0"></span>
                <span>${formatInlineMarkdown(escapeHtml(item))}</span>
              </li>
            `
          )
          .join('');
      } else {
        highlightsBox.classList.add('hidden');
      }
    }

    if (bodyEl) {
      bodyEl.innerHTML = formatSummaryMarkdownHtml(data.summary_markdown || '');
    }

    if (latencyEl) {
      latencyEl.textContent = formatLatencyText(data.latency_ms ?? 0, Boolean(data.cached));
    }

    setSummaryFooterEnabled(true);
    showSummaryModalView('content');
  }

  async function fetchDocumentSummary(doc, style) {
    if (!doc) return;
    const token = ++state.summaryRequestToken;
    state.summaryStyle = style;
    state.summaryData = null;

    updateSummaryStylePills(style);
    setSummaryFooterEnabled(false);

    const loadingText = document.getElementById('summary-loading-text');
    const latencyEl = document.getElementById('summary-latency-label');
    if (loadingText) {
      loadingText.textContent =
        doc.page_count === 1
          ? 'Reading and summarizing 1 page...'
          : `Reading and summarizing all ${doc.page_count} pages...`;
    }
    if (latencyEl) {
      latencyEl.textContent = 'Summarizing...';
    }

    showSummaryModalView('loading');

    try {
      const data = await apiFetch(
        `/api/documents/${encodeURIComponent(doc.doc_id)}/summarize`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ style }),
        }
      );

      // Ignore stale responses if the user switched styles or closed the modal
      if (token !== state.summaryRequestToken || !state.summaryDoc) {
        return;
      }

      state.summaryData = data;
      renderSummaryContent(data);

      if (state.activeTab === 'audit') {
        await loadAuditLogs();
      }
    } catch (err) {
      if (token !== state.summaryRequestToken || !state.summaryDoc) {
        return;
      }
      const errMsgEl = document.getElementById('summary-error-message');
      if (errMsgEl) {
        errMsgEl.textContent = err.message;
      }
      if (latencyEl) {
        latencyEl.textContent = 'Summary failed';
      }
      showSummaryModalView('error');
      showToast(`Summarization failed: ${err.message}`, 'error');
    }
  }

  function openSummaryModal(docId, style = 'detailed') {
    const doc = state.documents.find((d) => d.doc_id === docId);
    if (!doc) {
      showToast('Document not found in workspace.', 'warning');
      return;
    }

    state.summaryDoc = doc;
    state.summaryStyle = style;

    const modal = document.getElementById('summary-modal');
    const filenameEl = document.getElementById('summary-modal-filename');
    const pagesEl = document.getElementById('summary-modal-pages');

    if (filenameEl) {
      filenameEl.textContent = doc.filename;
      filenameEl.title = doc.filename;
    }
    if (pagesEl) {
      pagesEl.textContent = `${doc.page_count} ${doc.page_count === 1 ? 'Page' : 'Pages'}`;
    }
    setSummaryModalModeBadge(state.health?.mode || 'demo');

    if (modal) {
      modal.classList.remove('hidden');
      modal.classList.add('flex');
    }

    fetchDocumentSummary(doc, style);
  }

  function closeSummaryModal() {
    state.summaryDoc = null;
    state.summaryData = null;
    state.summaryRequestToken += 1;
    const modal = document.getElementById('summary-modal');
    if (modal) {
      modal.classList.add('hidden');
      modal.classList.remove('flex');
    }
  }

  function buildSummaryExportMarkdown(data) {
    const styleLabels = {
      brief: 'Brief',
      detailed: 'Detailed',
      bullets: 'Key Bullets',
    };
    const styleLabel = styleLabels[data.style] || data.style;
    const modeLabel = data.mode === 'gemini' ? 'Gemini API' : 'Demo Mode (Local Extractive)';

    const lines = [
      `# Document Summary: ${data.filename}`,
      '',
      `- **Style:** ${styleLabel}`,
      `- **Pages:** ${data.page_count}`,
      `- **Mode:** ${modeLabel}`,
      `- **Generated At:** ${data.timestamp}`,
      '',
    ];

    if (Array.isArray(data.key_highlights) && data.key_highlights.length > 0) {
      lines.push('## Key Highlights');
      for (const item of data.key_highlights) {
        lines.push(`- ${item}`);
      }
      lines.push('');
    }

    lines.push(data.summary_markdown || '');
    lines.push('');
    return lines.join('\n');
  }

  async function copySummaryToClipboard() {
    if (!state.summaryData) return;
    const copyBtn = document.getElementById('summary-copy-btn');
    try {
      await navigator.clipboard.writeText(buildSummaryExportMarkdown(state.summaryData));
      const span = copyBtn?.querySelector('span');
      if (span) {
        span.textContent = 'Copied!';
        setTimeout(() => {
          span.textContent = 'Copy Summary';
        }, 1600);
      }
      showToast('Summary copied to clipboard.', 'success');
    } catch {
      showToast('Could not access clipboard in this browser context.', 'warning');
    }
  }

  function downloadSummaryMarkdown() {
    if (!state.summaryData) return;
    const markdown = buildSummaryExportMarkdown(state.summaryData);
    const stem = state.summaryData.filename
      .replace(/\.[^/.]+$/, '')
      .replace(/[<>:"/\\|?*]+/g, '_')
      .trim() || 'document';
    const downloadFilename = `${stem}_summary.md`;

    const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = downloadFilename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);

    showToast(`Downloaded ${downloadFilename}`, 'success');
  }

  // =========================================================================
  // 8. TAB NAVIGATION, SIDEBAR TOGGLE & EVENT LISTENERS
  // =========================================================================
  function switchTab(tabName) {
    state.activeTab = tabName;

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('bg-white', active);
      btn.classList.toggle('text-indigo-700', active);
      btn.classList.toggle('shadow-sm', active);
      btn.classList.toggle('text-slate-600', !active);
      btn.classList.toggle('hover:text-slate-900', !active);
    });

    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('hidden', panel.id !== `tab-${tabName}`);
    });

    if (tabName === 'chunks') {
      loadExplorerChunks();
    } else if (tabName === 'audit') {
      loadAuditLogs();
    }
  }

  function toggleMobileSidebar(forceOpen = null) {
    const sidebar = document.getElementById('sidebar');
    const backdrop = document.getElementById('sidebar-backdrop');
    if (!sidebar || !backdrop) return;

    const shouldOpen =
      forceOpen !== null ? forceOpen : sidebar.classList.contains('-translate-x-full');

    sidebar.classList.toggle('-translate-x-full', !shouldOpen);
    backdrop.classList.toggle('hidden', !shouldOpen);
  }

  function bindEvents() {
    // Tab switching
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    // Mobile sidebar controls
    document.getElementById('mobile-sidebar-btn')?.addEventListener('click', () => toggleMobileSidebar());
    document.getElementById('mobile-sidebar-close')?.addEventListener('click', () => toggleMobileSidebar(false));
    document.getElementById('sidebar-backdrop')?.addEventListener('click', () => toggleMobileSidebar(false));

    // Drag-and-drop upload zone
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');

    dropZone?.addEventListener('click', () => fileInput?.click());
    dropZone?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput?.click();
      }
    });
    fileInput?.addEventListener('change', (e) => handleFileUpload(e.target.files));

    ['dragenter', 'dragover'].forEach((evt) => {
      dropZone?.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add('border-indigo-500', 'bg-indigo-50');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropZone?.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove('border-indigo-500', 'bg-indigo-50');
      });
    });
    dropZone?.addEventListener('drop', (e) => {
      if (e.dataTransfer?.files?.length) {
        handleFileUpload(e.dataTransfer.files);
      }
    });

    // Load Sample Documents button
    document.getElementById('load-samples-btn')?.addEventListener('click', handleLoadSamples);

    // Search Scope Select All / Clear
    document.getElementById('select-all-docs-btn')?.addEventListener('click', () => {
      state.documents.forEach((d) => state.selectedDocIds.add(d.doc_id));
      renderDocumentList();
    });
    document.getElementById('clear-docs-selection-btn')?.addEventListener('click', () => {
      state.selectedDocIds.clear();
      renderDocumentList();
    });

    // Document list delegated clicks (checkbox, inspect chunks, delete)
    document.getElementById('document-list')?.addEventListener('change', (e) => {
      const checkbox = e.target.closest('[data-doc-checkbox]');
      if (!checkbox) return;
      const docId = checkbox.dataset.docCheckbox;
      if (checkbox.checked) {
        state.selectedDocIds.add(docId);
      } else {
        state.selectedDocIds.delete(docId);
      }
      renderDocumentList();
    });

    document.getElementById('document-list')?.addEventListener('click', (e) => {
      const summarizeBtn = e.target.closest('[data-summarize-doc]');
      if (summarizeBtn) {
        toggleMobileSidebar(false);
        openSummaryModal(summarizeBtn.dataset.summarizeDoc, 'detailed');
        return;
      }

      const inspectBtn = e.target.closest('[data-inspect-doc]');
      if (inspectBtn) {
        state.explorerDocId = inspectBtn.dataset.inspectDoc;
        toggleMobileSidebar(false);
        switchTab('chunks');
        return;
      }

      const deleteBtn = e.target.closest('[data-delete-doc]');
      if (deleteBtn) {
        openDeleteModal(deleteBtn.dataset.deleteDoc);
      }
    });

    // Q&A workspace header "Summarize Active Document" shortcut
    document.getElementById('summarize-active-doc-btn')?.addEventListener('click', () => {
      const activeDoc = getActiveDocumentForSummary();
      if (!activeDoc) {
        showToast('Upload a document or load samples first.', 'warning');
        return;
      }
      openSummaryModal(activeDoc.doc_id, 'detailed');
    });

    // Document Summary modal controls
    document.getElementById('summary-modal-close-btn')?.addEventListener('click', closeSummaryModal);
    document.getElementById('summary-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'summary-modal') closeSummaryModal();
    });
    document.querySelectorAll('.summary-style-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextStyle = btn.dataset.summaryStyle;
        if (!state.summaryDoc || !nextStyle) return;
        fetchDocumentSummary(state.summaryDoc, nextStyle);
      });
    });
    document.getElementById('summary-retry-btn')?.addEventListener('click', () => {
      if (state.summaryDoc) {
        fetchDocumentSummary(state.summaryDoc, state.summaryStyle);
      }
    });
    document.getElementById('summary-copy-btn')?.addEventListener('click', copySummaryToClipboard);
    document.getElementById('summary-download-btn')?.addEventListener('click', downloadSummaryMarkdown);

    // Delete modal buttons
    document.getElementById('delete-cancel-btn')?.addEventListener('click', closeDeleteModal);
    document.getElementById('delete-confirm-btn')?.addEventListener('click', confirmDeleteDocument);
    document.getElementById('delete-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'delete-modal') closeDeleteModal();
    });

    // Chat form & auto-expanding textarea
    const questionInput = document.getElementById('question-input');
    questionInput?.addEventListener('input', () => {
      questionInput.style.height = 'auto';
      questionInput.style.height = `${Math.min(questionInput.scrollHeight, 144)}px`;
    });
    questionInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        submitQuestion(questionInput.value);
      }
    });
    document.getElementById('query-form')?.addEventListener('submit', (e) => {
      e.preventDefault();
      submitQuestion(questionInput?.value || '');
    });

    document.getElementById('clear-chat-btn')?.addEventListener('click', () => {
      state.messages = [];
      renderChatFeed();
    });

    // Delegated chat events: starter chips, citation pills, passages accordion, copy answer
    document.getElementById('chat-container')?.addEventListener('click', async (e) => {
      const starterBtn = e.target.closest('[data-starter-question]');
      if (starterBtn) {
        submitQuestion(starterBtn.dataset.starterQuestion);
        return;
      }

      const citBtn = e.target.closest('[data-citation-chunk]');
      if (citBtn) {
        highlightCitedPassage(citBtn.dataset.citationMsg, citBtn.dataset.citationChunk);
        return;
      }

      const toggleBtn = e.target.closest('[data-toggle-passages]');
      if (toggleBtn) {
        const msg = state.messages.find((m) => m.id === toggleBtn.dataset.togglePassages);
        if (msg) {
          msg.passagesExpanded = !msg.passagesExpanded;
          renderChatFeed();
        }
        return;
      }

      const copyBtn = e.target.closest('[data-copy-answer]');
      if (copyBtn) {
        const msg = state.messages.find((m) => m.id === copyBtn.dataset.copyAnswer);
        if (msg && msg.answer) {
          try {
            await navigator.clipboard.writeText(msg.answer);
            const span = copyBtn.querySelector('span');
            if (span) {
              span.textContent = 'Copied!';
              setTimeout(() => {
                span.textContent = 'Copy Answer';
              }, 1600);
            }
            showToast('Answer copied to clipboard.', 'success');
          } catch {
            showToast('Could not access clipboard in this browser context.', 'warning');
          }
        }
      }
    });

    // Chunk Explorer filters
    document.getElementById('chunk-doc-select')?.addEventListener('change', (e) => {
      state.explorerDocId = e.target.value;
      loadExplorerChunks();
    });
    document.getElementById('chunk-search-input')?.addEventListener('input', (e) => {
      state.explorerSearch = e.target.value;
      clearTimeout(chunkSearchTimer);
      chunkSearchTimer = setTimeout(loadExplorerChunks, 180);
    });

    // Audit Trail filters & modal
    document.querySelectorAll('.audit-filter-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.auditFilter = btn.dataset.auditFilter;
        document.querySelectorAll('.audit-filter-btn').forEach((other) => {
          const active = other === btn;
          other.className = active
            ? 'audit-filter-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white transition'
            : 'audit-filter-btn px-3 py-1.5 rounded-lg text-xs font-semibold bg-slate-100 text-slate-600 hover:bg-slate-200 transition';
        });
        loadAuditLogs();
      });
    });

    document.getElementById('audit-refresh-btn')?.addEventListener('click', loadAuditLogs);
    document.getElementById('audit-table-body')?.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-view-audit]');
      if (btn) openAuditModal(btn.dataset.viewAudit);
    });

    document.getElementById('audit-modal-close-btn')?.addEventListener('click', closeAuditModal);
    document.getElementById('audit-modal')?.addEventListener('click', (e) => {
      if (e.target.id === 'audit-modal') closeAuditModal();
    });
    document.getElementById('audit-modal-copy-btn')?.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(state.activeModalJson);
        showToast('Audit JSON copied to clipboard.', 'success');
      } catch {
        showToast('Could not copy audit JSON.', 'warning');
      }
    });

    // Close open modals on Escape
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeSummaryModal();
        closeAuditModal();
        closeDeleteModal();
        toggleMobileSidebar(false);
      }
    });
  }

  // =========================================================================
  // STARTUP
  // =========================================================================
  document.addEventListener('DOMContentLoaded', async () => {
    bindEvents();
    renderChatFeed();
    await refreshWorkspace();
  });
})();
