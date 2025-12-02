"""
Test the Hugging Face version's proper noun detection feature
"""

import sys
sys.path.insert(0, r'C:\Models\ai-assistantv1\AI-Writing_Assistant\backend')

from app.nlp_pipeline import init_engines, analyze_text

def test():
    """Test proper noun detection in Hugging Face version."""

    print("Initializing engines...")
    init_engines()

    print("\n" + "=" * 60)
    print("Testing Proper Noun Detection in Hugging Face Version")
    print("=" * 60)

    test_cases = [
        ("In one of trumps first acts", "lowercase 'trumps'"),
        ("In one of Trumps first acts", "capitalized 'Trumps' without apostrophe"),
        ("In one of Trump's first acts", "correct possessive"),
        ("googles headquarters are in California", "lowercase 'googles'"),
        ("Googles headquarters are in California", "capitalized 'Googles'"),
        ("Google's headquarters are in California", "correct possessive"),
        ("biden and trump met yesterday", "two lowercase proper nouns"),
        ("Biden and Trump met yesterday", "correctly capitalized"),
    ]

    for text, description in test_cases:
        print(f"\n{description}:")
        print(f"  Input: \"{text}\"")

        issues, meta = analyze_text(text)

        # Filter to only proper noun issues
        propn_issues = [i for i in issues if i.rule and 'PROPER_NOUN' in i.rule]

        if propn_issues:
            for issue in propn_issues:
                error_text = text[issue.start:issue.end]
                print(f"  Detected: '{error_text}' -> {issue.suggestions}")
                print(f"  Message: {issue.message}")
        else:
            print("  No proper noun issues detected")

    # Specific test for the exact case from the user's feedback
    print("\n" + "=" * 60)
    print("MAIN TEST: User's exact example")
    print("=" * 60)

    text = "In one of Trumps first acts back in the White House, he pardoned nearly all Jan. 6, 2021, defendants."

    print(f"\nText: \"{text}\"")

    issues, meta = analyze_text(text)

    # Look for "Trumps" specifically
    trumps_found = False
    for issue in issues:
        error_text = text[issue.start:issue.end]
        if error_text == "Trumps":
            trumps_found = True
            print(f"\n[SUCCESS] 'Trumps' detected!")
            print(f"  Rule: {issue.rule}")
            print(f"  Message: {issue.message}")
            print(f"  Suggestions: {issue.suggestions}")

    if not trumps_found:
        print("\n[FAIL] 'Trumps' was NOT detected")
        print("\nAll issues detected:")
        for issue in issues:
            error_text = text[issue.start:issue.end]
            print(f"  - '{error_text}': {issue.suggestions}")

    print("\n" + "=" * 60)
    print(f"Performance: {meta['processing_ms']}ms total")
    if 'proper_noun_rules_ms' in meta['breakdown']:
        print(f"  Proper noun detection: {meta['breakdown']['proper_noun_rules_ms']}ms")
    print("=" * 60)

if __name__ == "__main__":
    test()
