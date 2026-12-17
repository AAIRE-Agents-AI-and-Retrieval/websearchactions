from wsa.cli.generate import _validate_grounded_payload


def test_grounded_payload_pairs_questions_and_shortens_answer():
    entry = {
        "id": "ashland",
        "website_url": "https://www.ashlandhistory.org/",
        "llm_annotation": {
            "description": "Ashland County Historical Society museums and tours.",
            "topics": ["museum tours", "Ashland history"],
            "items": ["self-guided tours"],
        },
    }
    payload = {
        "target_domain": "Personal Blogs / Niche Topics",
        "expected_answer": (
            "The Ashland County Historical Society maintains four museums. "
            "Self-guided tours for two locations cost $10. "
            "Contact email is info@example.org."
        ),
        "known_site": {
            "question": (
                "Using the search bar on https://www.ashlandhistory.org/, "
                "what is the price for a self-guided tour of two museum locations?"
            ),
            "focus": "self-guided tour price",
            "expected_keywords": ["self-guided tours", "$10"],
        },
        "unknown_site": {
            "question": (
                "What is the price for a self-guided tour of two Ashland County "
                "Historical Society museum locations?"
            ),
            "focus": "self-guided tour price",
            "expected_keywords": ["self-guided tours", "$10"],
        },
    }
    evidence = {
        "source_urls": ["https://www.ashlandhistory.org/museums"],
        "evidence_items": [
            {
                "text": (
                    "The Ashland County Historical Society maintains four museums. "
                    "Self-guided tours for two locations cost $10."
                )
            }
        ],
    }

    validated = _validate_grounded_payload(entry, payload, evidence)

    assert "Using the search bar" not in validated["known_site"]["question"]
    assert "https://www.ashlandhistory.org/" in validated["known_site"]["question"]
    assert "https://www.ashlandhistory.org/" not in validated["unknown_site"]["question"]
    assert validated["expected_answer"] == "Self-guided tours for two locations cost $10."
    assert validated["expected_source_url"] == "https://www.ashlandhistory.org/museums"
