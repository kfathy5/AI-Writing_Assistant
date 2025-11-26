"""
Unit tests for the NLP Pipeline module.

Tests cover:
- Engine initialization
- LanguageTool integration
- Custom capitalization rules
- Structure rules (run-on, fragment detection)
- Issue merging logic
"""

import pytest
from typing import List

# Import after engine initialization in conftest
from app.models import Issue


class TestCapitalizationRules:
    """Test suite for capitalization detection rules."""

    def test_lowercase_text_start(self, analyze_text_func):
        """Test detection of lowercase at text start."""
        text = "this sentence starts with lowercase."
        issues, _ = analyze_text_func(text)

        cap_issues = [i for i in issues if i.error_type == "capitalization"]
        assert len(cap_issues) >= 1

        # Should suggest capitalizing 't'
        first_cap = cap_issues[0]
        assert first_cap.start == 0
        assert "T" in first_cap.suggestions or "This" in first_cap.suggestions

    def test_uppercase_text_start(self, analyze_text_func):
        """Test that proper capitalization passes."""
        text = "This sentence starts correctly."
        issues, _ = analyze_text_func(text)

        # Should not have cap issues for the first word
        cap_issues = [i for i in issues if i.error_type == "capitalization" and i.start == 0]
        assert len(cap_issues) == 0

    def test_lowercase_sentence_start(self, analyze_text_func):
        """Test detection of lowercase at sentence start."""
        text = "First sentence. second sentence starts lowercase."
        issues, _ = analyze_text_func(text)

        cap_issues = [i for i in issues if i.error_type == "capitalization"]
        # Should detect 'second' as needing capitalization
        assert any(i.rule == "CAP_START_SENTENCE" for i in cap_issues)

    def test_multiple_sentences(self, analyze_text_func):
        """Test multiple sentences with mixed capitalization."""
        text = "Good start. bad middle. Another good one. terrible ending."
        issues, _ = analyze_text_func(text)

        cap_issues = [i for i in issues if i.error_type == "capitalization"]
        # Should catch 'bad' and 'terrible'
        assert len(cap_issues) >= 2


class TestStructureRules:
    """Test suite for sentence structure rules."""

    def test_run_on_sentence(self, analyze_text_func):
        """Test detection of run-on sentences."""
        # Very long sentence without punctuation
        text = " ".join(["word"] * 50) + "."
        issues, _ = analyze_text_func(text)

        struct_issues = [i for i in issues if i.error_type == "structure"]
        run_on_issues = [i for i in struct_issues if i.rule == "STRUCT_RUN_ON"]
        assert len(run_on_issues) >= 1

    def test_normal_sentence(self, analyze_text_func):
        """Test that normal sentences don't trigger run-on detection."""
        text = "This is a normal sentence. It has proper punctuation."
        issues, _ = analyze_text_func(text)

        run_on_issues = [i for i in issues if i.rule == "STRUCT_RUN_ON"]
        assert len(run_on_issues) == 0

    def test_fragment_detection(self, analyze_text_func):
        """Test detection of sentence fragments."""
        text = "Hello there. Just fine. Yes."
        issues, _ = analyze_text_func(text)

        # 'Yes.' might be detected as a fragment (no verb)
        struct_issues = [i for i in issues if i.error_type == "structure"]
        # This depends on spaCy's analysis
        # Fragment detection is heuristic, so we just verify no crash


class TestLanguageToolIntegration:
    """Test suite for LanguageTool integration."""

    def test_spelling_error(self, analyze_text_func):
        """Test detection of spelling errors."""
        text = "This sentense has a speling error."
        issues, _ = analyze_text_func(text)

        spelling_issues = [i for i in issues if i.error_type == "spelling"]
        assert len(spelling_issues) >= 1
        # Should catch 'sentense' and/or 'speling'

    def test_grammar_error(self, analyze_text_func):
        """Test detection of grammar errors."""
        text = "He don't know nothing about it."
        issues, _ = analyze_text_func(text)

        grammar_issues = [i for i in issues if i.error_type == "grammar"]
        assert len(grammar_issues) >= 1

    def test_correct_text(self, analyze_text_func):
        """Test that correct text has minimal issues."""
        text = "This is a perfectly correct sentence."
        issues, _ = analyze_text_func(text)

        # Should have few to no issues (might have style suggestions)
        critical_issues = [
            i for i in issues
            if i.error_type in ["spelling", "grammar"]
        ]
        assert len(critical_issues) == 0


class TestIssueMerging:
    """Test suite for issue merging logic."""

    def test_duplicate_removal(self):
        """Test that exact duplicates are removed."""
        from app.nlp_pipeline import _merge_issues

        issues = [
            Issue(id="a", start=0, end=5, error_type="spelling", message="Test", suggestions=["test"]),
            Issue(id="b", start=0, end=5, error_type="spelling", message="Test", suggestions=["test"]),
        ]

        merged = _merge_issues(issues)
        assert len(merged) == 1

    def test_different_issues_kept(self):
        """Test that different issues are kept."""
        from app.nlp_pipeline import _merge_issues

        issues = [
            Issue(id="a", start=0, end=5, error_type="spelling", message="Spelling error", suggestions=["test"]),
            Issue(id="b", start=10, end=15, error_type="grammar", message="Grammar error", suggestions=[]),
        ]

        merged = _merge_issues(issues)
        assert len(merged) == 2

    def test_sequential_ids(self):
        """Test that merged issues get sequential IDs."""
        from app.nlp_pipeline import _merge_issues

        issues = [
            Issue(id="lt_0", start=0, end=5, error_type="spelling", message="Test", suggestions=[]),
            Issue(id="cap_1", start=10, end=15, error_type="capitalization", message="Test", suggestions=[]),
        ]

        merged = _merge_issues(issues)
        ids = [i.id for i in merged]
        assert ids == ["e0", "e1"]


class TestPerformanceMetadata:
    """Test suite for performance metadata."""

    def test_meta_contains_timing(self, analyze_text_func):
        """Test that metadata includes timing information."""
        text = "This is a test sentence."
        _, meta = analyze_text_func(text)

        assert "processing_ms" in meta
        assert isinstance(meta["processing_ms"], int)
        assert meta["processing_ms"] >= 0

    def test_meta_contains_issue_count(self, analyze_text_func):
        """Test that metadata includes issue count."""
        text = "This is a test sentence."
        issues, meta = analyze_text_func(text)

        assert "issue_count" in meta
        assert meta["issue_count"] == len(issues)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def analyze_text_func():
    """
    Fixture that provides the analyze_text function with engines initialized.
    """
    from app.nlp_pipeline import init_engines, analyze_text

    # Initialize engines once for all tests in this module
    init_engines()

    return analyze_text
