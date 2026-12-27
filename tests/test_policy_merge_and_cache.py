from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from guardrail_core.policy import (
    BASE_PROFILES,
    CompiledPolicyCache,
    MAX_ENABLED_TOPICS,
    MAX_TOTAL_TOPICS,
    resolve_policy,
)


def test_profile_and_override_deep_merge():
    assert BASE_PROFILES["default"]["matrix"]["prompt_injection"]["output"] == "off"
    assert BASE_PROFILES["permissive"]["matrix"]["prompt_injection"]["output"] == "off"
    assert BASE_PROFILES["strict"]["matrix"]["prompt_injection"]["output"] == "block"

    resolved = resolve_policy(
        "default",
        {
            "matrix": {"pii": {"input": "block"}},
            "thresholds": {"prompt_injection": 0.55},
            "failure_mode": "fail_close",
        },
    )
    assert resolved.category_action("pii", "input") == "block"
    assert resolved.category_action("pii", "output") == "warn"
    assert resolved.inj_threshold == 0.55
    assert resolved.unsafe_threshold == 0.50
    assert resolved.failure_mode == "fail_close"


def test_action_off_disables_category():
    resolved = resolve_policy("default", {"matrix": {"pii": {"input": "off"}}})
    assert resolved.category_action("pii", "input") == "none"


def test_rule_topic_and_allowlist_overrides():
    base = {
        "custom_rules": [
            {
                "rule_key": "r1",
                "kind": "keyword",
                "category": "secrets",
                "action": "log",
                "keywords": ["alpha"],
            }
        ],
        "allowlists": [
            {"id": "a1", "category": "pii", "kind": "exact", "value": "2800 0000"}
        ],
        "semantic_topics": [
            {
                "topic_key": "t1",
                "hypothesis": "tender pricing",
                "action": "warn",
                "threshold": 0.65,
            }
        ],
    }
    ov = {
        "rule_overrides": {"r1": {"action": "block"}},
        "allowlist_disabled": ["a1"],
        "topic_overrides": {"t1": {"action": "block", "threshold": 0.8}},
    }
    resolved = resolve_policy(base, ov)
    assert resolved.custom_rules[0].action == "block"
    assert resolved.allowlists[0].enabled is False
    assert resolved.semantic_topics[0].action == "block"
    assert resolved.semantic_topics[0].threshold == 0.8


def test_policy_hash_reflects_full_policy_while_cache_hits_on_compiled_hash():
    cache = CompiledPolicyCache(maxsize=2)
    r1 = resolve_policy(
        "default",
        {"custom_rules": [{"rule_key": "k1", "kind": "keyword", "category": "pii", "keywords": ["foo"]}]},
    )
    r2 = resolve_policy(
        "default",
        {
            "matrix": {"pii": {"input": "block"}},
            "thresholds": {"prompt_injection": 0.55},
            "custom_rules": [{"rule_key": "k1", "kind": "keyword", "category": "pii", "keywords": ["foo"]}],
        },
    )
    r3 = resolve_policy(
        "default",
        {"custom_rules": [{"rule_key": "k2", "kind": "keyword", "category": "pii", "keywords": ["bar"]}]},
    )
    assert r1.policy_hash != r2.policy_hash
    assert r1.compiled_hash == r2.compiled_hash
    assert len(r1.policy_hash) == 32

    _, hit1 = cache.get_or_compile(r1)
    _, hit2 = cache.get_or_compile(r2)
    _, hit3 = cache.get_or_compile(r3)
    assert hit1 is False
    assert hit2 is True
    assert hit3 is False
    assert len(cache) == 2


def test_invalid_policy_caps_and_unknown_keys_rejected():
    topics = [
        {"topic_key": f"t{i}", "hypothesis": f"hyp {i}"}
        for i in range(MAX_ENABLED_TOPICS + 1)
    ]
    with pytest.raises(ValueError, match="maximum 16"):
        resolve_policy("default", {"semantic_topics": topics})

    too_many_disabled = [
        {"topic_key": f"d{i}", "hypothesis": f"hyp {i}", "enabled": False}
        for i in range(MAX_TOTAL_TOPICS + 1)
    ]
    with pytest.raises(ValueError):
        resolve_policy("default", {"semantic_topics": too_many_disabled})

    with pytest.raises(ValueError, match="unknown profile"):
        resolve_policy("nonexistent")

    with pytest.raises(ValueError, match="unknown detector pack"):
        resolve_policy("default", {"detector_packs": ["unknown_pack"]})

    with pytest.raises(ValueError, match="unknown detector id"):
        resolve_policy("default", {"disabled_detectors": ["not-a-detector"]})

    with pytest.raises(ValueError, match="unknown threshold key"):
        resolve_policy("default", {"thresholds": {"bogus_key": 0.5}})


def test_compiled_policy_cache_thread_safety():
    cache = CompiledPolicyCache(maxsize=4)
    policies = [
        resolve_policy(
            "default",
            {
                "custom_rules": [
                    {
                        "rule_key": f"r-{i}",
                        "kind": "keyword",
                        "category": "pii",
                        "keywords": [f"token-{i}"],
                    }
                ]
            },
        )
        for i in range(10)
    ]

    def _worker(worker_id: int) -> None:
        for step in range(50):
            pol = policies[(worker_id * 7 + step) % len(policies)]
            compiled, _ = cache.get_or_compile(pol)
            assert compiled.policy_hash == pol.compiled_hash

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(8)))

    assert len(cache) <= 4

