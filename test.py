
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
    extract_recommendations
)

sample_transcript = """
Today is my first day at IBM.

I was very excited and nervous.
I took a deep breath before entering the office.

I received my temporary visitor ID card.
I met my colleagues and enjoyed a tea break.

My manager asked me to complete the onboarding
documents by Monday.

We decided to schedule another team meeting
next Friday.

One question remains unanswered:
When will the permanent access card be activated?

If you have questions, comment below.
Please subscribe to my channel for more videos.
"""


def run_test(name, function):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    try:
        result = function(sample_transcript)
        print(result)

    except Exception as error:
        print(f"ERROR: {error}")


run_test(
    "ACTION ITEMS",
    extract_action_items
)

run_test(
    "KEY DECISIONS",
    extract_key_decisions
)

run_test(
    "UNRESOLVED QUESTIONS",
    extract_questions
)

run_test(
    "RECOMMENDATIONS",
    extract_recommendations
)
