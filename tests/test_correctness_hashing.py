"""Slice 14: the committed correctness prompt set and the hashing of output streams.

The hash values written out below are known vectors: they were computed once with hashlib from
the byte strings named next to them, and they pin the hash format. Changing the format changes
them, which is the point: a result file hashed one way must never be compared with one hashed
another way.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

import correctness  # noqa: E402

PROMPTS = ROOT / "bench" / "prompts" / "correctness_v1.jsonl"
GENERATOR = ROOT / "bench" / "prompts" / "make_correctness_v1.py"

# sha256 of b"[]"
EMPTY_TOKENS = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
# sha256 of b""
EMPTY_TEXT = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Hash of a token list


def test_empty_token_list_has_the_known_hash():
    assert correctness.hash_tokens([]) == EMPTY_TOKENS


def test_token_list_hash_is_sha256_of_compact_json_in_utf8():
    assert correctness.hash_tokens([" the", " cat"]) == sha(b'[" the"," cat"]')
    assert correctness.hash_tokens([791, 8415]) == sha(b"[791,8415]")
    assert correctness.hash_tokens(["é"]) == sha('["é"]'.encode())


def test_token_order_matters():
    assert correctness.hash_tokens(["a", "b"]) != correctness.hash_tokens(["b", "a"])
    assert correctness.hash_tokens([1, 2]) != correctness.hash_tokens([2, 1])


def test_token_boundaries_matter():
    # Same text, different tokens: a correctness check must see this as a difference.
    assert correctness.hash_tokens(["ab"]) != correctness.hash_tokens(["a", "b"])
    assert correctness.hash_tokens(["a", ""]) != correctness.hash_tokens(["a"])


def test_token_ids_and_token_strings_never_hash_alike():
    assert correctness.hash_tokens([1]) != correctness.hash_tokens(["1"])


def test_tuple_and_list_hash_alike():
    assert correctness.hash_tokens((" a", " b")) == correctness.hash_tokens([" a", " b"])


@pytest.mark.parametrize(
    "bad",
    [
        [1, "a"],
        [True],
        [1.0],
        [None],
        [["a"]],
        "abc",
        b"abc",
        None,
        [-1],
    ],
)
def test_bad_token_lists_are_errors_not_hashes(bad):
    with pytest.raises((TypeError, ValueError)):
        correctness.hash_tokens(bad)


def test_lone_surrogate_is_an_error_not_a_hash():
    with pytest.raises(ValueError):
        correctness.hash_tokens(["\ud800"])


# Hash of text


def test_empty_text_has_the_known_hash():
    assert correctness.hash_text("") == EMPTY_TEXT


def test_text_hash_is_sha256_of_utf8():
    assert correctness.hash_text(" the cat") == sha(b" the cat")
    assert correctness.hash_text("café") == sha("café".encode())


def test_text_hash_is_not_normalised():
    # "é" as one code point and as "e" plus a combining accent are different outputs.
    assert correctness.hash_text("é") != correctness.hash_text("é")


@pytest.mark.parametrize("bad", [None, b"abc", 1, ["a"]])
def test_text_hash_needs_a_string(bad):
    with pytest.raises(TypeError):
        correctness.hash_text(bad)


def test_text_and_token_hashes_of_the_same_output_differ():
    assert correctness.hash_text("") != correctness.hash_tokens([])


# First difference


def test_equal_streams_have_no_difference():
    assert correctness.first_difference([], []) is None
    assert correctness.first_difference(["a", "b"], ["a", "b"]) is None
    assert correctness.first_difference((1, 2), [1, 2]) is None


def test_first_difference_is_the_first_unequal_position():
    assert correctness.first_difference(["a", "b", "c"], ["x", "b", "c"]) == 0
    assert correctness.first_difference(["a", "b", "c"], ["a", "b", "x"]) == 2
    assert correctness.first_difference(["a", "b", "c", "d"], ["a", "x", "c", "y"]) == 1


def test_a_prefix_differs_where_the_shorter_stream_ends():
    assert correctness.first_difference(["a", "b"], ["a", "b", "c"]) == 2
    assert correctness.first_difference(["a", "b", "c"], ["a"]) == 1
    assert correctness.first_difference([], ["a"]) == 0


def test_first_difference_does_not_treat_ids_and_strings_as_equal():
    assert correctness.first_difference([1], ["1"]) == 0


# The committed prompt set


def test_prompt_file_matches_its_recorded_sha256():
    recorded = correctness.PROMPT_SETS["correctness_v1"]
    assert sha(PROMPTS.read_bytes()) == recorded


def test_prompt_set_record_names_the_file_its_digest_and_count():
    record = correctness.prompt_set_record("correctness_v1")
    prompts = correctness.load_prompt_set("correctness_v1")
    assert record == {
        "name": "correctness_v1",
        "path": "bench/prompts/correctness_v1.jsonl",
        "sha256": correctness.PROMPT_SETS["correctness_v1"],
        "count": len(prompts),
    }


def test_prompt_set_has_short_medium_and_long_prompts_in_file_order():
    prompts = correctness.load_prompt_set("correctness_v1")
    buckets = [p.bucket for p in prompts]
    assert set(buckets) == {"short", "medium", "long"}
    assert buckets == sorted(buckets, key=["short", "medium", "long"].index)
    for bucket in ("short", "medium", "long"):
        assert buckets.count(bucket) >= 4


def test_prompt_lengths_grow_by_bucket_and_fit_the_context():
    # Words and characters, not tokens: no tokenizer is available offline. The Qwen tokenizer
    # splits numbers into single digits, so the digit-heavy long prompts are bounded by characters
    # as well: at three characters per token, 9500 characters is under 3200 tokens, inside the
    # 4096 token context minus the 128 output tokens. The real prompt token counts arrive with the
    # first reference pass (slice 16), which records the usage the engine returns.
    prompts = correctness.load_prompt_set("correctness_v1")
    words = {b: [len(p.prompt.split()) for p in prompts if p.bucket == b] for b in ("short", "medium", "long")}
    assert max(words["short"]) < 60
    assert min(words["medium"]) >= 200 and max(words["medium"]) < 700
    assert min(words["long"]) >= 1000 and max(words["long"]) <= 2000
    assert max(len(p.prompt) for p in prompts) <= 9500


def test_generator_reproduces_the_committed_file_byte_for_byte(tmp_path):
    out = tmp_path / "out.jsonl"
    subprocess.run([sys.executable, str(GENERATOR), "--out", str(out)], check=True, cwd=tmp_path)
    assert out.read_bytes() == PROMPTS.read_bytes()


def test_unknown_prompt_set_is_an_error():
    with pytest.raises(KeyError):
        correctness.load_prompt_set("correctness_v0")


def test_edited_prompt_file_is_refused(tmp_path):
    copy = tmp_path / "correctness_v1.jsonl"
    copy.write_bytes(PROMPTS.read_bytes().replace(b"the", b"teh", 1))
    with pytest.raises(correctness.PromptSetError, match="sha256"):
        correctness.load_prompt_set("correctness_v1", path=copy)


# Prompt file parsing (fixtures, not the committed set)


def line(id_, bucket, prompt):
    return json.dumps({"id": id_, "bucket": bucket, "prompt": prompt}) + "\n"


def test_parse_reads_records_in_order():
    text = line("short-01", "short", "One.") + line("medium-01", "medium", "Two.")
    prompts = correctness.parse_prompts(text)
    assert [(p.id, p.bucket, p.prompt) for p in prompts] == [
        ("short-01", "short", "One."),
        ("medium-01", "medium", "Two."),
    ]


@pytest.mark.parametrize(
    "text, problem",
    [
        ("", "no prompts"),
        (line("short-01", "short", "a").rstrip("\n"), "newline"),
        (line("short-01", "short", "a") + "\n", "line 2"),
        ("not json\n", "line 1"),
        ("[1]\n", "line 1"),
        (line("short-01", "short", "a") + line("short-01", "short", "b"), "duplicate"),
        (line("short-01", "tiny", "a"), "bucket"),
        (line("medium-01", "short", "a"), "id"),
        (line("short-1", "short", "a"), "id"),
        (line("short-01", "short", ""), "empty"),
        (json.dumps({"id": "short-01", "bucket": "short", "prompt": 3}) + "\n", "prompt"),
        (json.dumps({"id": "short-01", "bucket": "short"}) + "\n", "keys"),
        (json.dumps({"id": "short-01", "bucket": "short", "prompt": "a", "extra": 1}) + "\n", "keys"),
    ],
)
def test_parse_refuses_a_bad_prompt_file(text, problem):
    with pytest.raises(correctness.PromptSetError, match=problem):
        correctness.parse_prompts(text)
