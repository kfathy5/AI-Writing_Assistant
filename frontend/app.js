/**
 * Writing AI Assistant - Frontend Application
 *
 * Handles:
 * - Editor text management
 * - API communication for grammar checking
 * - Error highlighting with underlines
 * - Suggestion popup display and interaction
 * - Ignore/Ignore All functionality
 * - Character counting and validation
 */

// =============================================================================
// Configuration
// =============================================================================

const CONFIG = {
    API_BASE_URL: '',  // Empty string for same-origin deployment (HF Spaces)
    MAX_TEXT_LENGTH: 5000,
    DEBOUNCE_DELAY: 300,
    TOAST_DURATION: 3000,
};

// =============================================================================
// State Management
// =============================================================================

const state = {
    issues: [],              // Current issues from API
    ignoredWords: new Set(), // Words marked as "Ignore All"
    ignoredIds: new Set(),   // Individual issue IDs marked as "Ignore"
    isChecking: false,       // Loading state
    lastText: '',            // Last checked text (for comparison)
};

// =============================================================================
// DOM Elements
// =============================================================================

const elements = {
    // Editor
    editor: document.getElementById('editor'),
    charCount: document.getElementById('char-count'),
    charLimit: document.getElementById('char-limit'),

    // Buttons
    btnCheck: document.getElementById('btn-check'),
    btnClear: document.getElementById('btn-clear'),
    btnCopy: document.getElementById('btn-copy'),
    btnPaste: document.getElementById('btn-paste'),

    // Language
    languageSelect: document.getElementById('language-select'),

    // Status
    statusIndicator: document.getElementById('status-indicator'),
    statusText: document.querySelector('.status-text'),

    // Popup
    suggestionPopup: document.getElementById('suggestion-popup'),

    // Results
    resultsPanel: document.getElementById('results-panel'),
    errorList: document.getElementById('error-list'),
    issueCount: document.getElementById('issue-count'),
    processingTime: document.getElementById('processing-time'),

    // Toast
    toastContainer: document.getElementById('toast-container'),

    // Tabs
    tabs: document.querySelectorAll('.tab'),
    panels: document.querySelectorAll('.panel'),
};

// =============================================================================
// Initialization
// =============================================================================

document.addEventListener('DOMContentLoaded', init);

function init() {
    // Set character limit display
    elements.charLimit.textContent = CONFIG.MAX_TEXT_LENGTH;

    // Attach event listeners
    attachEventListeners();

    // Check API health
    checkApiHealth();

    // Update initial char count
    updateCharCount();
}

function attachEventListeners() {
    // Editor events
    elements.editor.addEventListener('input', handleEditorInput);
    elements.editor.addEventListener('click', handleEditorClick);
    elements.editor.addEventListener('keydown', handleEditorKeydown);

    // Button events
    elements.btnCheck.addEventListener('click', handleCheckGrammar);
    elements.btnClear.addEventListener('click', handleClear);
    elements.btnCopy.addEventListener('click', handleCopy);
    elements.btnPaste.addEventListener('click', handlePaste);

    // Tab events
    elements.tabs.forEach(tab => {
        tab.addEventListener('click', handleTabClick);
    });

    // Click outside popup to close
    document.addEventListener('click', handleDocumentClick);

    // Keyboard shortcut: Ctrl+Enter to check
    document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            handleCheckGrammar();
        }
    });
}

// =============================================================================
// API Communication
// =============================================================================

async function checkApiHealth() {
    try {
        const response = await fetch(`${CONFIG.API_BASE_URL}/health`);
        if (response.ok) {
            setStatus('ready', 'Ready');
        } else {
            setStatus('error', 'API Error');
        }
    } catch (error) {
        setStatus('error', 'Offline');
        console.error('API health check failed:', error);
    }
}

async function checkGrammar(text, language = 'en') {
    const response = await fetch(`${CONFIG.API_BASE_URL}/api/check_grammar`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text, language }),
    });

    if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
    }

    return response.json();
}

// =============================================================================
// Event Handlers
// =============================================================================

function handleEditorInput() {
    updateCharCount();

    // Clear issues when text changes significantly
    if (state.issues.length > 0) {
        const currentText = getPlainText();
        if (currentText !== state.lastText) {
            // Text has changed, we may want to re-check
            // For now, just update the char count
        }
    }
}

function handleEditorClick(event) {
    const target = event.target;

    // Check if clicked on an error underline
    if (target.classList.contains('error-underline')) {
        event.stopPropagation();
        const issueId = target.dataset.issueId;
        const issue = state.issues.find(i => i.id === issueId);

        if (issue) {
            showSuggestionPopup(issue, target);
        }
    } else {
        hideSuggestionPopup();
    }
}

function handleEditorKeydown(event) {
    // Close popup on Escape
    if (event.key === 'Escape') {
        hideSuggestionPopup();
    }
}

async function handleCheckGrammar() {
    const text = getPlainText();

    // Validation
    if (!text.trim()) {
        showToast('Please enter some text to check.', 'info');
        return;
    }

    if (text.length > CONFIG.MAX_TEXT_LENGTH) {
        showToast(`Text exceeds maximum length of ${CONFIG.MAX_TEXT_LENGTH} characters.`, 'error');
        return;
    }

    // Prevent double-checking
    if (state.isChecking) return;

    setCheckingState(true);
    hideSuggestionPopup();

    try {
        const language = elements.languageSelect.value;
        const data = await checkGrammar(text, language);

        state.issues = data.issues || [];
        state.lastText = text;
        state.ignoredIds.clear(); // Reset ignored IDs for new check

        // Filter out globally ignored words
        const filteredIssues = filterIgnoredIssues(state.issues, text);

        // Render underlines and results
        renderTextWithIssues(text, filteredIssues);
        renderResultsPanel(text, filteredIssues, data.meta);

        if (filteredIssues.length === 0) {
            showToast('No issues found! Your text looks good.', 'success');
        } else {
            showToast(`Found ${filteredIssues.length} issue(s).`, 'info');
        }

    } catch (error) {
        console.error('Grammar check failed:', error);
        showToast(`Error: ${error.message}`, 'error');
        setStatus('error', 'Error');
    } finally {
        setCheckingState(false);
    }
}

function handleClear() {
    elements.editor.innerHTML = '';
    state.issues = [];
    state.ignoredIds.clear();
    state.lastText = '';

    updateCharCount();
    hideResultsPanel();
    hideSuggestionPopup();

    elements.editor.focus();
}

async function handleCopy() {
    const text = getPlainText();

    try {
        await navigator.clipboard.writeText(text);
        showToast('Text copied to clipboard!', 'success');
    } catch (error) {
        console.error('Copy failed:', error);
        showToast('Failed to copy text.', 'error');
    }
}

async function handlePaste() {
    try {
        const text = await navigator.clipboard.readText();
        elements.editor.innerText = text;
        updateCharCount();
        elements.editor.focus();
    } catch (error) {
        console.error('Paste failed:', error);
        showToast('Failed to paste. Please use Ctrl+V.', 'info');
    }
}

function handleTabClick(event) {
    const tab = event.currentTarget;

    if (tab.disabled) return;

    // Update tab states
    elements.tabs.forEach(t => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
    });
    tab.classList.add('active');
    tab.setAttribute('aria-selected', 'true');

    // Update panel visibility
    const panelId = tab.getAttribute('aria-controls');
    elements.panels.forEach(p => {
        p.classList.remove('active');
        p.hidden = true;
    });

    const activePanel = document.getElementById(panelId);
    if (activePanel) {
        activePanel.classList.add('active');
        activePanel.hidden = false;
    }
}

function handleDocumentClick(event) {
    // Close popup if clicking outside
    if (!elements.suggestionPopup.contains(event.target) &&
        !event.target.classList.contains('error-underline')) {
        hideSuggestionPopup();
    }
}

// =============================================================================
// Text Processing
// =============================================================================

function getPlainText() {
    return elements.editor.innerText || '';
}

function updateCharCount() {
    const text = getPlainText();
    const count = text.length;

    elements.charCount.textContent = count;

    // Update styling based on count
    const charCounter = elements.charCount.parentElement;
    charCounter.classList.remove('warning', 'error');

    if (count > CONFIG.MAX_TEXT_LENGTH) {
        charCounter.classList.add('error');
    } else if (count > CONFIG.MAX_TEXT_LENGTH * 0.9) {
        charCounter.classList.add('warning');
    }
}

// =============================================================================
// Issue Rendering
// =============================================================================

function filterIgnoredIssues(issues, text) {
    return issues.filter(issue => {
        // Check if this specific issue is ignored
        if (state.ignoredIds.has(issue.id)) {
            return false;
        }

        // Check if this word is globally ignored
        const word = text.slice(issue.start, issue.end);
        if (state.ignoredWords.has(word)) {
            return false;
        }

        return true;
    });
}

function renderTextWithIssues(text, issues) {
    if (!issues.length) {
        elements.editor.innerHTML = escapeHtml(text);
        return;
    }

    // Sort issues by start position, then by end position (longer spans first)
    const sorted = [...issues].sort((a, b) => {
        if (a.start !== b.start) return a.start - b.start;
        return b.end - a.end; // Longer spans first for same start
    });

    // Filter out overlapping issues (keep only non-overlapping)
    const nonOverlapping = [];
    let lastEnd = -1;

    for (const issue of sorted) {
        // Skip issues that start before the last processed end (overlapping)
        if (issue.start >= lastEnd) {
            nonOverlapping.push(issue);
            lastEnd = issue.end;
        }
    }

    let result = '';
    let cursor = 0;

    nonOverlapping.forEach(issue => {
        // Add text before this issue
        if (issue.start > cursor) {
            result += escapeHtml(text.slice(cursor, issue.start));
        }

        // Add underlined error span
        const errorText = text.slice(issue.start, issue.end);
        result += `<span class="error-underline ${issue.error_type}" data-issue-id="${issue.id}">${escapeHtml(errorText)}</span>`;

        cursor = issue.end;
    });

    // Add remaining text
    if (cursor < text.length) {
        result += escapeHtml(text.slice(cursor));
    }

    elements.editor.innerHTML = result;
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// =============================================================================
// Results Panel
// =============================================================================

function renderResultsPanel(text, issues, meta) {
    elements.issueCount.textContent = issues.length;

    if (meta && meta.processing_ms !== undefined) {
        elements.processingTime.textContent = `Processed in ${meta.processing_ms}ms`;
    }

    if (issues.length === 0) {
        elements.errorList.innerHTML = `
            <div class="no-issues">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
                    <polyline points="22,4 12,14.01 9,11.01"/>
                </svg>
                <p>No issues found! Your text looks great.</p>
            </div>
        `;
    } else {
        const items = issues.map(issue => {
            const snippet = text.slice(issue.start, issue.end);
            return `
                <div class="error-item" data-issue-id="${issue.id}">
                    <span class="error-badge ${issue.error_type}">${issue.error_type}</span>
                    <div class="error-content">
                        <div class="error-text"><mark>${escapeHtml(snippet)}</mark></div>
                        <div class="error-message">${escapeHtml(issue.message)}</div>
                    </div>
                </div>
            `;
        });

        elements.errorList.innerHTML = items.join('');

        // Add click handlers to error items
        elements.errorList.querySelectorAll('.error-item').forEach(item => {
            item.addEventListener('click', () => {
                const issueId = item.dataset.issueId;
                const underline = elements.editor.querySelector(`[data-issue-id="${issueId}"]`);

                if (underline) {
                    underline.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    // Highlight briefly
                    underline.style.backgroundColor = 'rgba(25, 118, 210, 0.2)';
                    setTimeout(() => {
                        underline.style.backgroundColor = '';
                    }, 1000);
                }
            });
        });
    }

    showResultsPanel();
}

function showResultsPanel() {
    elements.resultsPanel.classList.remove('hidden');
}

function hideResultsPanel() {
    elements.resultsPanel.classList.add('hidden');
}

// =============================================================================
// Suggestion Popup
// =============================================================================

function showSuggestionPopup(issue, targetEl) {
    const popup = elements.suggestionPopup;

    // Build popup content
    let html = `
        <div class="popup-header">
            <span class="popup-error-type ${issue.error_type}">${issue.error_type}</span>
            <p class="popup-message">${escapeHtml(issue.message)}</p>
        </div>
    `;

    // Suggestions
    if (issue.suggestions && issue.suggestions.length > 0) {
        html += '<div class="popup-suggestions">';
        issue.suggestions.forEach(suggestion => {
            html += `<div class="suggestion-item" data-suggestion="${escapeHtml(suggestion)}">${escapeHtml(suggestion)}</div>`;
        });
        html += '</div>';
    }

    // Action buttons
    html += `
        <div class="popup-actions">
            <button class="btn btn-secondary" id="popup-ignore">Ignore</button>
            <button class="btn btn-secondary" id="popup-ignore-all">Ignore All</button>
        </div>
    `;

    popup.innerHTML = html;

    // Position popup
    const rect = targetEl.getBoundingClientRect();
    const popupRect = popup.getBoundingClientRect();

    let left = rect.left + window.scrollX;
    let top = rect.bottom + window.scrollY + 4;

    // Ensure popup doesn't go off screen
    if (left + 320 > window.innerWidth) {
        left = window.innerWidth - 330;
    }
    if (left < 10) {
        left = 10;
    }

    popup.style.left = `${left}px`;
    popup.style.top = `${top}px`;
    popup.classList.remove('hidden');

    // Attach event handlers
    popup.querySelectorAll('.suggestion-item').forEach(item => {
        item.addEventListener('click', () => {
            applySuggestion(issue, item.dataset.suggestion);
        });
    });

    document.getElementById('popup-ignore').addEventListener('click', () => {
        ignoreIssue(issue);
    });

    document.getElementById('popup-ignore-all').addEventListener('click', () => {
        ignoreAllOccurrences(issue);
    });
}

function hideSuggestionPopup() {
    elements.suggestionPopup.classList.add('hidden');
}

// =============================================================================
// Issue Actions
// =============================================================================

function applySuggestion(issue, suggestion) {
    const text = getPlainText();
    const before = text.slice(0, issue.start);
    const after = text.slice(issue.end);
    const newText = before + suggestion + after;

    elements.editor.innerText = newText;
    updateCharCount();
    hideSuggestionPopup();

    // Re-check grammar with new text
    handleCheckGrammar();
}

function ignoreIssue(issue) {
    state.ignoredIds.add(issue.id);

    // Re-render with filtered issues
    const text = getPlainText();
    const filteredIssues = filterIgnoredIssues(state.issues, text);

    renderTextWithIssues(text, filteredIssues);
    renderResultsPanel(text, filteredIssues, { processing_ms: 0 });

    hideSuggestionPopup();
}

function ignoreAllOccurrences(issue) {
    const text = getPlainText();
    const word = text.slice(issue.start, issue.end);

    state.ignoredWords.add(word);

    // Re-render with filtered issues
    const filteredIssues = filterIgnoredIssues(state.issues, text);

    renderTextWithIssues(text, filteredIssues);
    renderResultsPanel(text, filteredIssues, { processing_ms: 0 });

    hideSuggestionPopup();

    showToast(`"${word}" will be ignored in future checks.`, 'info');
}

// =============================================================================
// UI State Management
// =============================================================================

function setCheckingState(isChecking) {
    state.isChecking = isChecking;

    const btnText = elements.btnCheck.querySelector('.btn-text');
    const btnLoading = elements.btnCheck.querySelector('.btn-loading');

    if (isChecking) {
        elements.btnCheck.disabled = true;
        btnText.classList.add('hidden');
        btnLoading.classList.remove('hidden');
        setStatus('loading', 'Checking...');
    } else {
        elements.btnCheck.disabled = false;
        btnText.classList.remove('hidden');
        btnLoading.classList.add('hidden');
        setStatus('ready', 'Ready');
    }
}

function setStatus(status, text) {
    elements.statusIndicator.className = 'status-indicator';

    if (status === 'error') {
        elements.statusIndicator.classList.add('error');
    } else if (status === 'loading') {
        elements.statusIndicator.classList.add('loading');
    }

    elements.statusText.textContent = text;
}

// =============================================================================
// Toast Notifications
// =============================================================================

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;

    elements.toastContainer.appendChild(toast);

    // Auto-remove after duration
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(100%)';
        setTimeout(() => {
            toast.remove();
        }, 300);
    }, CONFIG.TOAST_DURATION);
}

// =============================================================================
// Utility Functions
// =============================================================================

function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}
