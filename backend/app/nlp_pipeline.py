"""
NLP Pipeline for the Writing AI Assistant.

This module contains the core NLP processing logic including:
- spaCy tokenization and sentence detection
- LanguageTool grammar and spelling checks
- Custom capitalization rules
- Sentence structure heuristics (run-on, fragments)
- Issue merging and deduplication

All processing is optimized for local laptop execution.
"""

import time
from typing import List, Dict, Tuple, Optional, Any
from spacy.tokens import Doc

from .models import Issue
from .config import settings
from .logging_utils import (
    logger,
    log_function_time,
    log_nlp_pipeline,
    PerformanceMetrics
)


# =============================================================================
# Global NLP Engine References
# =============================================================================

# These are initialized once at startup for efficiency
_nlp = None  # spaCy model
_lt_tool = None  # LanguageTool instance

# =============================================================================
# Custom Suggestion Enhancements
# =============================================================================

# Common misspellings and their correct forms (for tech/modern terms)
CUSTOM_SUGGESTIONS = {
    # AI-related terms
    "al-generated": ["AI-generated"],
    "ai-generated": ["AI-generated"],
    "Al-generated": ["AI-generated"],
    "al generated": ["AI-generated"],
    "ai generated": ["AI-generated"],
    "AIgenerated": ["AI-generated"],
    "algenerated": ["AI-generated"],
    "al-powered": ["AI-powered"],
    "ai-powered": ["AI-powered"],
    "al-driven": ["AI-driven"],
    "ai-driven": ["AI-driven"],
    "al-based": ["AI-based"],
    "ai-based": ["AI-based"],
    "chatgpt": ["ChatGPT"],
    "openai": ["OpenAI"],
    "llm": ["LLM"],
    "gpt": ["GPT"],
    "nlp": ["NLP"],
    # Common tech terms
    "javascript": ["JavaScript"],
    "typescript": ["TypeScript"],
    "github": ["GitHub"],
    "stackoverflow": ["Stack Overflow"],
    "api": ["API"],
    "apis": ["APIs"],
    "url": ["URL"],
    "urls": ["URLs"],
    "html": ["HTML"],
    "css": ["CSS"],
    "sql": ["SQL"],
    "nosql": ["NoSQL"],
    # Common typos (missing letters)
    "tol": ["tool"],
    "ool": ["tool", "cool", "pool"],
    "toos": ["tools", "toes"],
    "wirting": ["writing"],
    "writting": ["writing"],
    "writng": ["writing"],
    "witing": ["writing"],
    "sentense": ["sentence"],
    "sentance": ["sentence"],
    "grammer": ["grammar"],
    "gramar": ["grammar"],
    "speling": ["spelling"],
    "spellig": ["spelling"],
    "paragrah": ["paragraph"],
    "paragrph": ["paragraph"],
    "langauge": ["language"],
    "languae": ["language"],
    "langage": ["language"],
    "recieve": ["receive"],
    "recive": ["receive"],
    "beleive": ["believe"],
    "belive": ["believe"],
    "occured": ["occurred"],
    "occuring": ["occurring"],
    "definately": ["definitely"],
    "definatly": ["definitely"],
    "seperate": ["separate"],
    "seperately": ["separately"],
    "accomodate": ["accommodate"],
    "occurence": ["occurrence"],
    "necesary": ["necessary"],
    "neccessary": ["necessary"],
    "untill": ["until"],
    "becuase": ["because"],
    "becasue": ["because"],
    "beacuse": ["because"],
    "thier": ["their"],
    "freind": ["friend"],
    "wierd": ["weird"],
    "wich": ["which"],
    "whith": ["with"],
    "alot": ["a lot"],
    "dont": ["don't"],
    "cant": ["can't"],
    "wont": ["won't"],
    "didnt": ["didn't"],
    "doesnt": ["doesn't"],
    "isnt": ["isn't"],
    "wasnt": ["wasn't"],
    "havent": ["haven't"],
    "hasnt": ["hasn't"],
    "wouldnt": ["wouldn't"],
    "couldnt": ["couldn't"],
    "shouldnt": ["shouldn't"],
}

def _enhance_suggestions(error_text: str, original_suggestions: List[str]) -> List[str]:
    """
    Enhance suggestions with custom dictionary for tech terms.

    Args:
        error_text: The misspelled text
        original_suggestions: Suggestions from LanguageTool

    Returns:
        Enhanced list of suggestions with custom ones prepended
    """
    error_lower = error_text.lower().strip()

    # Check for exact match in custom suggestions
    if error_lower in CUSTOM_SUGGESTIONS:
        custom = CUSTOM_SUGGESTIONS[error_lower]
        # Prepend custom suggestions, avoid duplicates
        enhanced = custom.copy()
        for s in original_suggestions:
            if s not in enhanced:
                enhanced.append(s)
        return enhanced

    # Check for partial matches (e.g., "al-" at start might mean "AI-")
    if error_lower.startswith("al-") or error_lower.startswith("al "):
        # Suggest AI- version
        ai_version = "AI-" + error_text[3:]
        if ai_version not in original_suggestions:
            return [ai_version] + original_suggestions

    return original_suggestions


def init_engines() -> List[str]:
    """
    Initialize NLP engines (spaCy and LanguageTool).
    Called once during application startup.

    Returns:
        List of engine names that were successfully loaded

    Raises:
        RuntimeError: If critical engines fail to load
    """
    global _nlp, _lt_tool
    loaded_engines = []

    # Load spaCy model
    try:
        import spacy
        logger.info(f"Loading spaCy model: {settings.SPACY_MODEL}")
        _nlp = spacy.load(settings.SPACY_MODEL)
        loaded_engines.append(f"spaCy ({settings.SPACY_MODEL})")
        logger.info("spaCy model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load spaCy model: {e}")
        raise RuntimeError(f"Failed to load spaCy model: {e}")

    # Load LanguageTool
    try:
        import language_tool_python
        logger.info(f"Loading LanguageTool: {settings.LANGTOOL_LANGUAGE}")
        _lt_tool = language_tool_python.LanguageTool(settings.LANGTOOL_LANGUAGE)
        loaded_engines.append(f"LanguageTool ({settings.LANGTOOL_LANGUAGE})")
        logger.info("LanguageTool loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load LanguageTool: {e}")
        raise RuntimeError(f"Failed to load LanguageTool: {e}")

    return loaded_engines


def get_engines_status() -> Dict[str, bool]:
    """
    Check if NLP engines are initialized.

    Returns:
        Dictionary with engine status
    """
    return {
        "spacy": _nlp is not None,
        "language_tool": _lt_tool is not None
    }


def shutdown_engines() -> None:
    """
    Clean up NLP engines on shutdown.
    Releases resources held by LanguageTool.
    """
    global _lt_tool
    if _lt_tool is not None:
        try:
            _lt_tool.close()
            logger.info("LanguageTool closed successfully")
        except Exception as e:
            logger.warning(f"Error closing LanguageTool: {e}")
        _lt_tool = None


# =============================================================================
# Public API
# =============================================================================

def analyze_text(text: str, language: str = "en") -> Tuple[List[Issue], Dict[str, Any]]:
    """
    Run the full NLP pipeline on the input text.

    This is the main entry point for text analysis. It runs:
    1. spaCy tokenization and sentence detection
    2. LanguageTool grammar/spelling check
    3. Custom capitalization rules
    4. Sentence structure heuristics
    5. Issue merging and deduplication

    Args:
        text: The text to analyze (pre-validated by caller)
        language: Language code (currently only "en" supported)

    Returns:
        Tuple of (list of Issue objects, performance metadata)

    Raises:
        RuntimeError: If NLP engines are not initialized
    """
    if _nlp is None or _lt_tool is None:
        raise RuntimeError("NLP engines not initialized. Call init_engines() first.")

    metrics = PerformanceMetrics()
    metrics.start()

    # Step 1: Run spaCy for tokenization and sentence detection
    start = time.perf_counter()
    doc = _run_spacy(text)
    spacy_ms = (time.perf_counter() - start) * 1000
    metrics.checkpoint("spacy")

    # Step 2: Collect issues from all sources
    all_issues: List[Issue] = []

    # LanguageTool issues
    start = time.perf_counter()
    lt_issues = _run_language_tool(text)
    langtool_ms = (time.perf_counter() - start) * 1000
    metrics.checkpoint("language_tool")
    all_issues.extend(lt_issues)

    # Custom rules
    start = time.perf_counter()
    cap_issues = _run_capitalization_rules(text, doc)
    struct_issues = _run_structure_rules(text, doc)
    custom_rules_ms = (time.perf_counter() - start) * 1000
    metrics.checkpoint("custom_rules")
    all_issues.extend(cap_issues)
    all_issues.extend(struct_issues)

    # Step 3: Merge and deduplicate issues
    start = time.perf_counter()
    merged_issues = _merge_issues(all_issues)
    merge_ms = (time.perf_counter() - start) * 1000
    metrics.checkpoint("merge")

    # Sort issues by start position for consistent output
    merged_issues.sort(key=lambda x: (x.start, x.end))

    # Log performance metrics
    log_nlp_pipeline(
        spacy_ms=spacy_ms,
        langtool_ms=langtool_ms,
        custom_rules_ms=custom_rules_ms,
        merge_ms=merge_ms,
        total_issues=len(merged_issues)
    )

    # Build metadata
    meta = {
        "processing_ms": metrics.elapsed_ms(),
        "issue_count": len(merged_issues),
        "breakdown": {
            "spacy_ms": round(spacy_ms, 1),
            "language_tool_ms": round(langtool_ms, 1),
            "custom_rules_ms": round(custom_rules_ms, 1),
            "merge_ms": round(merge_ms, 1)
        }
    }

    return merged_issues, meta


# =============================================================================
# Internal Pipeline Functions
# =============================================================================

def _run_spacy(text: str) -> Doc:
    """
    Run spaCy NLP pipeline on text.

    Args:
        text: Input text

    Returns:
        spaCy Doc object with tokens, sentences, POS tags, etc.
    """
    return _nlp(text)


def _run_language_tool(text: str) -> List[Issue]:
    """
    Run LanguageTool grammar and spelling checker.

    Maps LanguageTool matches to Issue objects with proper
    error type classification based on rule IDs.

    Args:
        text: Input text

    Returns:
        List of Issue objects from LanguageTool
    """
    try:
        matches = _lt_tool.check(text)
    except Exception as e:
        logger.error(f"LanguageTool check failed: {e}")
        return []

    issues: List[Issue] = []

    for idx, match in enumerate(matches):
        # Get rule ID (handle different attribute names in different versions)
        rule_id = getattr(match, 'ruleId', None) or getattr(match, 'rule_id', None) or ""

        # Classify error type based on rule ID
        error_type = _classify_lt_error(rule_id)

        # Get offset and length (handle different attribute names)
        offset = getattr(match, 'offset', 0)
        error_length = getattr(match, 'errorLength', None) or getattr(match, 'error_length', 0)

        # Validate offsets
        start = offset
        end = offset + error_length

        if start < 0 or end <= start or end > len(text):
            logger.warning(f"Invalid offsets from LanguageTool: start={start}, end={end}")
            continue

        # Get message and replacements
        message = getattr(match, 'message', 'Grammar issue detected')
        replacements = getattr(match, 'replacements', []) or []

        # Get the actual error text and enhance suggestions
        error_text = text[start:end]
        enhanced_suggestions = _enhance_suggestions(error_text, replacements)

        issue = Issue(
            id=f"lt_{idx}",
            start=start,
            end=end,
            error_type=error_type,
            message=message,
            suggestions=enhanced_suggestions[:settings.MAX_SUGGESTIONS],
            rule=rule_id if rule_id else None
        )
        issues.append(issue)

    return issues


def _classify_lt_error(rule_id: str) -> str:
    """
    Classify LanguageTool error type based on rule ID.

    Args:
        rule_id: LanguageTool rule identifier

    Returns:
        Error type string: "spelling", "grammar", or "punctuation"
    """
    rule_upper = rule_id.upper()

    # Spelling-related rules
    if any(pattern in rule_upper for pattern in [
        "SPELLER", "MORFOLOGIK", "SPELL", "TYPO"
    ]):
        return "spelling"

    # Punctuation-related rules
    if any(pattern in rule_upper for pattern in [
        "PUNCTUATION", "COMMA", "PERIOD", "SEMICOLON",
        "COLON", "APOSTROPHE", "QUOTE", "DASH"
    ]):
        return "punctuation"

    # Default to grammar
    return "grammar"


def _run_capitalization_rules(text: str, doc: Doc) -> List[Issue]:
    """
    Run custom capitalization rules.

    Detects:
    1. Text not starting with a capital letter
    2. Sentences not starting with a capital letter

    Args:
        text: Original input text
        doc: spaCy Doc object

    Returns:
        List of capitalization Issue objects
    """
    issues: List[Issue] = []
    issue_counter = 0

    # Rule 1: First non-whitespace character should be uppercase
    stripped = text.lstrip()
    if stripped:
        first_char_idx = len(text) - len(stripped)
        first_char = stripped[0]

        if first_char.isalpha() and first_char.islower():
            issues.append(Issue(
                id=f"cap_{issue_counter}",
                start=first_char_idx,
                end=first_char_idx + 1,
                error_type="capitalization",
                message="Text should start with a capital letter.",
                suggestions=[first_char.upper()],
                rule="CAP_START_TEXT"
            ))
            issue_counter += 1

    # Rule 2: Each sentence should start with a capital letter
    for sent in doc.sents:
        if len(sent) == 0:
            continue

        first_token = sent[0]

        # Skip if already checked as first character of text
        if first_token.idx == 0:
            continue

        # Check if first token is alphabetic and lowercase
        if first_token.is_alpha and first_token.text[0].islower():
            # Don't flag if it's clearly a continuation (e.g., after colon in certain cases)
            issues.append(Issue(
                id=f"cap_{issue_counter}",
                start=first_token.idx,
                end=first_token.idx + len(first_token.text),
                error_type="capitalization",
                message="Sentence should start with a capital letter.",
                suggestions=[first_token.text.capitalize()],
                rule="CAP_START_SENTENCE"
            ))
            issue_counter += 1

    return issues


def _run_structure_rules(text: str, doc: Doc) -> List[Issue]:
    """
    Run sentence structure heuristics.

    Detects:
    1. Run-on sentences (very long without proper punctuation)
    2. Sentence fragments (very short without a verb)

    Args:
        text: Original input text
        doc: spaCy Doc object

    Returns:
        List of structure Issue objects
    """
    issues: List[Issue] = []
    issue_counter = 0

    for sent in doc.sents:
        sent_text = sent.text.strip()

        # Skip empty sentences
        if not sent_text:
            continue

        # Run-on sentence detection
        # Long sentence with many tokens but no internal punctuation
        token_count = len([t for t in sent if not t.is_space])
        if token_count > settings.RUN_ON_SENTENCE_THRESHOLD:
            # Check for lack of meaningful punctuation
            has_internal_punct = any(c in sent_text[:-1] for c in [',', ';', ':', '-'])
            if not has_internal_punct:
                issues.append(Issue(
                    id=f"struct_{issue_counter}",
                    start=sent.start_char,
                    end=sent.end_char,
                    error_type="structure",
                    message="This sentence appears to be a run-on. Consider splitting it into shorter sentences.",
                    suggestions=[],
                    rule="STRUCT_RUN_ON"
                ))
                issue_counter += 1

        # Fragment detection
        # Very short sentence without a verb
        if token_count < settings.FRAGMENT_SENTENCE_THRESHOLD:
            has_verb = any(
                token.pos_ in {"VERB", "AUX"}
                for token in sent
                if not token.is_space
            )

            # Also check if it looks like a title or heading (all caps, etc.)
            is_likely_heading = (
                sent_text.isupper() or
                sent_text.endswith(':') or
                not any(c in sent_text for c in '.!?')
            )

            if not has_verb and not is_likely_heading:
                issues.append(Issue(
                    id=f"struct_{issue_counter}",
                    start=sent.start_char,
                    end=sent.end_char,
                    error_type="structure",
                    message="This appears to be a sentence fragment. Consider adding a verb or combining with another sentence.",
                    suggestions=[],
                    rule="STRUCT_FRAGMENT"
                ))
                issue_counter += 1

    return issues


# =============================================================================
# Issue Merging and Deduplication
# =============================================================================

def _merge_issues(issues: List[Issue]) -> List[Issue]:
    """
    Merge and deduplicate issues from different sources.

    Strategy:
    1. Remove exact duplicates (same span, type, and rule)
    2. For overlapping issues, prefer:
       - More specific error types
       - Issues with more suggestions
    3. Assign new sequential IDs

    Args:
        issues: List of all issues from all sources

    Returns:
        Deduplicated and merged list of issues
    """
    if not issues:
        return []

    # First pass: remove exact duplicates
    seen: Dict[Tuple[int, int, str, Optional[str]], Issue] = {}
    for issue in issues:
        key = (issue.start, issue.end, issue.error_type, issue.rule)
        if key not in seen:
            seen[key] = issue
        else:
            # Keep the one with more suggestions
            existing = seen[key]
            if len(issue.suggestions) > len(existing.suggestions):
                seen[key] = issue

    # Second pass: handle overlapping issues
    unique_issues = list(seen.values())
    unique_issues.sort(key=lambda x: (x.start, x.end))

    merged: List[Issue] = []
    for issue in unique_issues:
        # Check for significant overlap with already-accepted issues
        has_significant_overlap = False
        for existing in merged:
            overlap = _calculate_overlap(
                (issue.start, issue.end),
                (existing.start, existing.end)
            )
            # If >80% overlap and same error type, skip
            if overlap > 0.8 and issue.error_type == existing.error_type:
                has_significant_overlap = True
                break

        if not has_significant_overlap:
            merged.append(issue)

    # Reassign IDs for clean sequential numbering
    for idx, issue in enumerate(merged):
        issue.id = f"e{idx}"

    return merged


def _calculate_overlap(span1: Tuple[int, int], span2: Tuple[int, int]) -> float:
    """
    Calculate the overlap ratio between two spans.

    Args:
        span1: (start, end) of first span
        span2: (start, end) of second span

    Returns:
        Overlap ratio (0.0 to 1.0) relative to the smaller span
    """
    start1, end1 = span1
    start2, end2 = span2

    overlap_start = max(start1, start2)
    overlap_end = min(end1, end2)

    if overlap_start >= overlap_end:
        return 0.0

    overlap_length = overlap_end - overlap_start
    smaller_span_length = min(end1 - start1, end2 - start2)

    if smaller_span_length == 0:
        return 0.0

    return overlap_length / smaller_span_length
