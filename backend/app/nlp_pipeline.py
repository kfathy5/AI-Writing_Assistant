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

# =============================================================================
# Proper Noun Dictionary
# =============================================================================

# Comprehensive dictionary of proper nouns for high-confidence corrections
# Format: "lowercase": {"capitalized": "ProperForm", "type": "ENTITY_TYPE"}
PROPER_NOUN_DICTIONARY = {
    # People - Political Figures (US)
    "trump": {"capitalized": "Trump", "type": "PERSON"},
    "biden": {"capitalized": "Biden", "type": "PERSON"},
    "obama": {"capitalized": "Obama", "type": "PERSON"},
    "clinton": {"capitalized": "Clinton", "type": "PERSON"},
    "bush": {"capitalized": "Bush", "type": "PERSON"},
    "reagan": {"capitalized": "Reagan", "type": "PERSON"},
    "kennedy": {"capitalized": "Kennedy", "type": "PERSON"},
    "lincoln": {"capitalized": "Lincoln", "type": "PERSON"},
    "washington": {"capitalized": "Washington", "type": "PERSON"},
    "jefferson": {"capitalized": "Jefferson", "type": "PERSON"},

    # People - Historical Figures
    "einstein": {"capitalized": "Einstein", "type": "PERSON"},
    "newton": {"capitalized": "Newton", "type": "PERSON"},
    "darwin": {"capitalized": "Darwin", "type": "PERSON"},
    "shakespeare": {"capitalized": "Shakespeare", "type": "PERSON"},
    "mozart": {"capitalized": "Mozart", "type": "PERSON"},
    "picasso": {"capitalized": "Picasso", "type": "PERSON"},
    "gandhi": {"capitalized": "Gandhi", "type": "PERSON"},
    "mandela": {"capitalized": "Mandela", "type": "PERSON"},

    # People - Contemporary Figures
    "musk": {"capitalized": "Musk", "type": "PERSON"},
    "bezos": {"capitalized": "Bezos", "type": "PERSON"},
    "gates": {"capitalized": "Gates", "type": "PERSON"},
    "zuckerberg": {"capitalized": "Zuckerberg", "type": "PERSON"},
    "jobs": {"capitalized": "Jobs", "type": "PERSON"},

    # Organizations - Tech Companies
    "google": {"capitalized": "Google", "type": "ORG"},
    "microsoft": {"capitalized": "Microsoft", "type": "ORG"},
    "apple": {"capitalized": "Apple", "type": "ORG"},
    "amazon": {"capitalized": "Amazon", "type": "ORG"},
    "facebook": {"capitalized": "Facebook", "type": "ORG"},
    "meta": {"capitalized": "Meta", "type": "ORG"},
    "netflix": {"capitalized": "Netflix", "type": "ORG"},
    "twitter": {"capitalized": "Twitter", "type": "ORG"},
    "tesla": {"capitalized": "Tesla", "type": "ORG"},
    "spacex": {"capitalized": "SpaceX", "type": "ORG"},
    "openai": {"capitalized": "OpenAI", "type": "ORG"},
    "nvidia": {"capitalized": "NVIDIA", "type": "ORG"},
    "intel": {"capitalized": "Intel", "type": "ORG"},
    "amd": {"capitalized": "AMD", "type": "ORG"},
    "ibm": {"capitalized": "IBM", "type": "ORG"},
    "oracle": {"capitalized": "Oracle", "type": "ORG"},
    "salesforce": {"capitalized": "Salesforce", "type": "ORG"},
    "adobe": {"capitalized": "Adobe", "type": "ORG"},

    # Organizations - Other Companies
    "walmart": {"capitalized": "Walmart", "type": "ORG"},
    "mcdonalds": {"capitalized": "McDonald's", "type": "ORG"},
    "starbucks": {"capitalized": "Starbucks", "type": "ORG"},
    "disney": {"capitalized": "Disney", "type": "ORG"},
    "nike": {"capitalized": "Nike", "type": "ORG"},
    "coca cola": {"capitalized": "Coca-Cola", "type": "ORG"},
    "pepsi": {"capitalized": "Pepsi", "type": "ORG"},

    # Organizations - Media & News
    "cnn": {"capitalized": "CNN", "type": "ORG"},
    "bbc": {"capitalized": "BBC", "type": "ORG"},
    "nytimes": {"capitalized": "NYTimes", "type": "ORG"},

    # Places - Countries
    "america": {"capitalized": "America", "type": "GPE"},
    "usa": {"capitalized": "USA", "type": "GPE"},
    "china": {"capitalized": "China", "type": "GPE"},
    "india": {"capitalized": "India", "type": "GPE"},
    "japan": {"capitalized": "Japan", "type": "GPE"},
    "germany": {"capitalized": "Germany", "type": "GPE"},
    "france": {"capitalized": "France", "type": "GPE"},
    "italy": {"capitalized": "Italy", "type": "GPE"},
    "spain": {"capitalized": "Spain", "type": "GPE"},
    "canada": {"capitalized": "Canada", "type": "GPE"},
    "mexico": {"capitalized": "Mexico", "type": "GPE"},
    "brazil": {"capitalized": "Brazil", "type": "GPE"},
    "russia": {"capitalized": "Russia", "type": "GPE"},
    "australia": {"capitalized": "Australia", "type": "GPE"},
    "england": {"capitalized": "England", "type": "GPE"},
    "britain": {"capitalized": "Britain", "type": "GPE"},
    "korea": {"capitalized": "Korea", "type": "GPE"},

    # Places - US States
    "california": {"capitalized": "California", "type": "GPE"},
    "texas": {"capitalized": "Texas", "type": "GPE"},
    "florida": {"capitalized": "Florida", "type": "GPE"},
    "newyork": {"capitalized": "NewYork", "type": "GPE"},

    # Places - Major Cities
    "london": {"capitalized": "London", "type": "GPE"},
    "paris": {"capitalized": "Paris", "type": "GPE"},
    "tokyo": {"capitalized": "Tokyo", "type": "GPE"},
    "beijing": {"capitalized": "Beijing", "type": "GPE"},
    "delhi": {"capitalized": "Delhi", "type": "GPE"},
    "moscow": {"capitalized": "Moscow", "type": "GPE"},
    "berlin": {"capitalized": "Berlin", "type": "GPE"},
    "rome": {"capitalized": "Rome", "type": "GPE"},
    "madrid": {"capitalized": "Madrid", "type": "GPE"},
    "sydney": {"capitalized": "Sydney", "type": "GPE"},
    "dubai": {"capitalized": "Dubai", "type": "GPE"},
    "singapore": {"capitalized": "Singapore", "type": "GPE"},
    "hongkong": {"capitalized": "Hong Kong", "type": "GPE"},
    "losangeles": {"capitalized": "Los Angeles", "type": "GPE"},
    "chicago": {"capitalized": "Chicago", "type": "GPE"},
    "houston": {"capitalized": "Houston", "type": "GPE"},
    "boston": {"capitalized": "Boston", "type": "GPE"},
    "seattle": {"capitalized": "Seattle", "type": "GPE"},
    "miami": {"capitalized": "Miami", "type": "GPE"},

    # Multi-word Proper Nouns - Places
    "new york": {"capitalized": "New York", "type": "GPE"},
    "los angeles": {"capitalized": "Los Angeles", "type": "GPE"},
    "san francisco": {"capitalized": "San Francisco", "type": "GPE"},
    "hong kong": {"capitalized": "Hong Kong", "type": "GPE"},
    "new delhi": {"capitalized": "New Delhi", "type": "GPE"},
    "united states": {"capitalized": "United States", "type": "GPE"},
    "united kingdom": {"capitalized": "United Kingdom", "type": "GPE"},
    "south korea": {"capitalized": "South Korea", "type": "GPE"},
    "north korea": {"capitalized": "North Korea", "type": "GPE"},
    "saudi arabia": {"capitalized": "Saudi Arabia", "type": "GPE"},

    # Multi-word Proper Nouns - Institutions/Buildings
    "white house": {"capitalized": "White House", "type": "FAC"},
    "capitol hill": {"capitalized": "Capitol Hill", "type": "FAC"},
    "pentagon": {"capitalized": "Pentagon", "type": "FAC"},
    "empire state": {"capitalized": "Empire State", "type": "FAC"},

    # Multi-word Proper Nouns - Organizations
    "european union": {"capitalized": "European Union", "type": "ORG"},
    "united nations": {"capitalized": "United Nations", "type": "ORG"},
    "world bank": {"capitalized": "World Bank", "type": "ORG"},
    "red cross": {"capitalized": "Red Cross", "type": "ORG"},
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


# =============================================================================
# Proper Noun Detection Helper Functions
# =============================================================================

def _normalize_entity_text(entity_text: str) -> str:
    """
    Normalize entity text for dictionary lookup.

    Handles multi-word entities by converting to lowercase and normalizing spacing.

    Args:
        entity_text: The entity text from spaCy (e.g., "New York", "trump")

    Returns:
        Normalized lowercase string for dictionary lookup
    """
    return entity_text.lower().strip()


def _is_possessive_pattern(token, doc: Doc) -> bool:
    """
    Detect if token should be in possessive form.

    Checks:
    1. Token ends with 's' without apostrophe
    2. Next token (or nearby token) is a noun (indicating possession)
    3. Token is not being used as a verb
    4. Context suggests possession relationship

    Args:
        token: Current spaCy token to analyze
        doc: Full spaCy Doc for context

    Returns:
        True if possessive pattern detected

    Examples:
        "trumps policies" -> True (possessive)
        "trumps first acts" -> True (possessive with adjective)
        "quality trumps quantity" -> False (verb)
        "the trumps are here" -> False (plural)
    """
    # Must end with 's' without apostrophe
    if not token.text.endswith('s') or "'" in token.text:
        return False

    # Get next token for context
    next_idx = token.i + 1
    if next_idx >= len(doc):
        return False

    next_token = doc[next_idx]

    # Check if token is being used as a verb (false positive)
    if token.pos_ == 'VERB':
        return False

    # Check for plural context (e.g., "the Trumps are...")
    if token.i > 0:
        prev_token = doc[token.i - 1]
        if prev_token.text.lower() == 'the' and next_token.pos_ in ['VERB', 'AUX']:
            return False  # Likely plural, not possessive

    # Check next token - should be a noun or an adjective modifying a noun
    if next_token.pos_ in ['NOUN', 'PROPN', 'PRON']:
        # Direct noun possession
        return True
    elif next_token.pos_ in ['ADJ', 'NUM']:  # Also check for numbers (first, second, etc.)
        # Adjective/Number - check if followed by a noun-like word (e.g., "trumps first acts")
        # Note: spaCy sometimes misclassifies nouns as verbs (e.g., "acts", "works")
        # So we look ahead and use lemma + context clues
        for offset in range(1, 4):  # Check up to 3 tokens ahead
            check_idx = token.i + 1 + offset
            if check_idx < len(doc):
                check_token = doc[check_idx]

                # Accept clear noun indicators
                if check_token.pos_ in ['NOUN', 'PROPN', 'PRON']:
                    return True

                # Special handling for words that can be both noun and verb
                # Common possessive patterns: "someone's first/second/last [acts/works/rights/duties/etc]"
                if check_token.pos_ == 'VERB':
                    # Check if it's likely being used as a noun by looking at lemma
                    # Words like "acts", "works", "rights", "duties" are commonly nouns after possessives
                    lemma = check_token.lemma_.lower()
                    noun_verb_words = {'act', 'work', 'right', 'duty', 'move', 'step', 'walk', 'run',
                                      'talk', 'strike', 'attempt', 'try', 'hit', 'miss', 'call', 'play'}
                    if lemma in noun_verb_words:
                        return True

    return False


def _should_correct_proper_noun(token, entity, doc: Doc) -> bool:
    """
    Determine if proper noun correction should be suggested.

    Prevents false positives by checking:
    - Token is not a common verb
    - Entity confidence is sufficient
    - Context makes sense for proper noun

    Args:
        token: spaCy token to check
        entity: spaCy entity span
        doc: Full document context

    Returns:
        True if correction should be suggested
    """
    # If token is clearly being used as a verb, skip
    # Example: "quality trumps quantity"
    if token.pos_ == 'VERB':
        return False

    # Check for verb-like context using dependency parsing
    if token.dep_ in ['ROOT', 'ccomp', 'xcomp', 'advcl']:
        # Token is in verb position in sentence structure
        # Additional check: if it's followed by an object, likely a verb
        if token.pos_ not in ['PROPN', 'NOUN']:
            return False

    # For PERSON entities, check if it's a common verb that happens to be a name
    if entity.label_ == 'PERSON':
        common_verbs = {'will', 'may', 'can', 'might', 'mark', 'grant', 'bill', 'rose'}
        if token.text.lower() in common_verbs:
            # Skip these unless there's strong evidence it's actually a name
            # (like being preceded by title, Mr., etc.)
            if token.i > 0:
                prev_token = doc[token.i - 1]
                if prev_token.text.lower() not in ['mr', 'mrs', 'ms', 'dr', 'president', 'senator']:
                    return False

    return True


def _generate_proper_noun_suggestions(token, entity, is_possessive: bool) -> List[str]:
    """
    Generate suggestions for proper noun corrections.

    Priority order:
    1. Check PROPER_NOUN_DICTIONARY for known proper nouns
    2. Use spaCy entity text if capitalized
    3. Fall back to title case

    Args:
        token: spaCy token to correct
        entity: spaCy entity span
        is_possessive: Whether possessive form needed

    Returns:
        List of suggestions (max 3), prioritized by confidence
    """
    suggestions = []

    # Normalize entity text for dictionary lookup
    entity_lower = _normalize_entity_text(entity.text)
    token_lower = token.text.lower()

    # Check dictionary first for known proper nouns
    base_form = None
    if entity_lower in PROPER_NOUN_DICTIONARY:
        base_form = PROPER_NOUN_DICTIONARY[entity_lower]["capitalized"]
    elif token_lower in PROPER_NOUN_DICTIONARY:
        base_form = PROPER_NOUN_DICTIONARY[token_lower]["capitalized"]
    # Check if removing 's' gives a match (for possessive forms)
    elif token_lower.endswith('s') and len(token_lower) > 2:
        potential_base = token_lower[:-1]
        if potential_base in PROPER_NOUN_DICTIONARY:
            base_form = PROPER_NOUN_DICTIONARY[potential_base]["capitalized"]
    # Use entity text if properly capitalized
    elif entity.text[0].isupper():
        base_form = entity.text
    # Default to title case
    else:
        base_form = token.text.capitalize()

    # Safety check - ensure base_form is not None
    if not base_form:
        base_form = token.text.capitalize()

    # Generate suggestions based on context
    if is_possessive:
        # For possessive forms, just add apostrophe-s to the base form
        # (e.g., "Google" -> "Google's", "Jones" -> "Jones's" or "Jones'")
        if base_form.endswith('s') or base_form.endswith('S'):
            # For names ending in 's': Jones -> Jones's (primary) or Jones' (alternative)
            suggestions.append(f"{base_form}'s")
            suggestions.append(f"{base_form}'")
        else:
            # Standard possessive: add 's
            suggestions.append(f"{base_form}'s")

        # Also offer non-possessive as alternative
        if base_form not in suggestions:
            suggestions.append(base_form)
    else:
        # Just capitalization correction
        suggestions.append(base_form)

    return suggestions[:settings.MAX_PROPER_NOUN_SUGGESTIONS]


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

    # Proper noun detection rules
    start = time.perf_counter()
    propn_issues = _run_proper_noun_rules(text, doc)
    propn_rules_ms = (time.perf_counter() - start) * 1000
    metrics.checkpoint("proper_noun_rules")
    all_issues.extend(propn_issues)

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
        propn_rules_ms=propn_rules_ms,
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
            "proper_noun_rules_ms": round(propn_rules_ms, 1),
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


def _run_proper_noun_rules(text: str, doc: Doc) -> List[Issue]:
    """
    Run proper noun capitalization and possessive detection rules.

    Detects:
    1. Lowercase proper nouns that should be capitalized
    2. Proper nouns in possessive form needing apostrophe

    Uses two approaches:
    1. spaCy's Named Entity Recognition for detected entities
    2. Dictionary lookup for known proper nouns not detected by spaCy

    Args:
        text: Original input text
        doc: spaCy Doc object with NER and POS tags

    Returns:
        List of proper noun Issue objects
    """
    # Check feature flag
    if not settings.ENABLE_PROPER_NOUN_DETECTION:
        return []

    issues: List[Issue] = []
    issue_counter = 0
    processed_positions = set()  # Track processed token positions to avoid duplicates

    try:
        # Approach 1: Check entities detected by spaCy
        for ent in doc.ents:
            # Only check relevant entity types
            if ent.label_ not in settings.PROPER_NOUN_ENTITY_TYPES:
                continue

            # Get root token (for multi-word entities)
            root_token = ent.root

            # Check if should correct (avoid false positives)
            if not _should_correct_proper_noun(root_token, ent, doc):
                continue

            # Determine if possessive pattern
            is_possessive = _is_possessive_pattern(root_token, doc)

            # Check if already properly formatted
            is_capitalized = root_token.text[0].isupper()
            has_apostrophe = "'" in root_token.text

            # Skip if already correct
            if is_capitalized and not is_possessive:
                # Already capitalized and doesn't need possessive - skip
                continue
            elif is_capitalized and is_possessive and has_apostrophe:
                # Already capitalized with apostrophe - skip
                continue
            elif not is_capitalized and not is_possessive:
                # Needs capitalization only
                pass
            elif is_capitalized and is_possessive and not has_apostrophe:
                # Capitalized but missing apostrophe - needs fixing!
                pass
            else:
                # Needs both capitalization and possessive
                pass

            # Generate suggestions
            suggestions = _generate_proper_noun_suggestions(
                root_token, ent, is_possessive
            )

            # Create issue with appropriate message
            if is_capitalized and is_possessive:
                message = "Proper noun needs possessive apostrophe"
            elif is_possessive:
                message = "Proper noun should be capitalized and in possessive form"
            else:
                message = "Proper noun should be capitalized"

            issue = Issue(
                id=f"propn_{issue_counter}",
                start=root_token.idx,
                end=root_token.idx + len(root_token.text),
                error_type="grammar",
                message=message,
                suggestions=suggestions,
                rule="PROPER_NOUN_POSSESSIVE" if is_possessive else "PROPER_NOUN_CAP"
            )

            issues.append(issue)
            processed_positions.add(root_token.idx)
            issue_counter += 1

        # Approach 2: Check all tokens against dictionary (for words spaCy missed)
        for token in doc:
            # Skip if already processed
            if token.idx in processed_positions:
                continue

            # Skip punctuation and spaces
            if token.is_punct or token.is_space:
                continue

            # Check if token (or its lowercase form) is in our dictionary
            # Also check if removing 's' gives a match (for possessive forms like "googles" or "Trumps")
            token_lower = token.text.lower()
            base_form = None

            if token_lower in PROPER_NOUN_DICTIONARY:
                base_form = token_lower
            elif token_lower.endswith('s') and len(token_lower) > 2:
                # Check if removing 's' gives a dictionary match
                potential_base = token_lower[:-1]
                if potential_base in PROPER_NOUN_DICTIONARY:
                    base_form = potential_base

            if base_form is None:
                continue

            # Skip if token is being used as a verb (like "quality trumps quantity")
            if token.pos_ == 'VERB':
                continue

            # Create a fake entity for consistency
            class FakeEntity:
                def __init__(self, text, label):
                    self.text = text
                    self.label_ = label
                    self.root = None

            fake_ent = FakeEntity(token.text, PROPER_NOUN_DICTIONARY[base_form]["type"])
            fake_ent.root = token

            # Additional check for verb-like context
            if token.dep_ in ['ROOT', 'ccomp', 'xcomp', 'advcl'] and token.pos_ not in ['PROPN', 'NOUN']:
                continue

            # Determine if possessive pattern
            is_possessive = _is_possessive_pattern(token, doc)

            # Check if already properly formatted
            is_capitalized = token.text[0].isupper()
            has_apostrophe = "'" in token.text

            # Skip if already correct
            if is_capitalized and not is_possessive:
                # Already capitalized and doesn't need possessive - skip
                continue
            elif is_capitalized and is_possessive and has_apostrophe:
                # Already capitalized with apostrophe - skip
                continue
            elif not is_capitalized and not is_possessive:
                # Needs capitalization only
                pass
            elif is_capitalized and is_possessive and not has_apostrophe:
                # Capitalized but missing apostrophe - needs fixing!
                pass
            else:
                # Needs both capitalization and possessive
                pass

            # Generate suggestions using dictionary
            suggestions = _generate_proper_noun_suggestions(
                token, fake_ent, is_possessive
            )

            # Create issue with appropriate message
            if is_capitalized and is_possessive:
                message = "Proper noun needs possessive apostrophe"
            elif is_possessive:
                message = "Proper noun should be capitalized and in possessive form"
            else:
                message = "Proper noun should be capitalized"

            issue = Issue(
                id=f"propn_{issue_counter}",
                start=token.idx,
                end=token.idx + len(token.text),
                error_type="grammar",
                message=message,
                suggestions=suggestions,
                rule="PROPER_NOUN_POSSESSIVE" if is_possessive else "PROPER_NOUN_CAP"
            )

            issues.append(issue)
            processed_positions.add(token.idx)
            issue_counter += 1

        return issues
    except Exception as e:
        # Log error but don't crash the entire pipeline
        logger.error(f"Error in proper noun detection: {e}")
        return []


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
        should_replace_existing = False
        replace_index = -1
        for idx, existing in enumerate(merged):
            overlap = _calculate_overlap(
                (issue.start, issue.end),
                (existing.start, existing.end)
            )
            # If >80% overlap, consider prioritization
            if overlap > 0.8:
                # Prioritize proper noun issues over LanguageTool issues
                if issue.rule and issue.rule.startswith("PROPER_NOUN"):
                    # Replace existing LanguageTool issue with proper noun issue
                    should_replace_existing = True
                    replace_index = idx
                    break
                elif issue.error_type == existing.error_type:
                    # Same error type, skip
                    has_significant_overlap = True
                    break

        if should_replace_existing:
            # Replace existing issue with proper noun issue
            merged[replace_index] = issue
        elif not has_significant_overlap:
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
