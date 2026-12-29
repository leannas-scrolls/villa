"""Public parsing behavior shared by the command-line entrypoints."""

import argparse

import pytest

from vesuvius.utils.cli import HyphenUnderscoreParser


@pytest.mark.parametrize("declared", ["--chunk-size", "--chunk_size"])
def test_aliases_preserve_values_defaults_and_help(declared):
    parser = HyphenUnderscoreParser(prog="demo")
    parser.add_argument(declared, type=int, default=8)
    alternate = "--chunk_size" if declared == "--chunk-size" else "--chunk-size"

    assert parser.parse_args([]).chunk_size == 8
    help_text = parser.format_help()
    assert declared in help_text
    assert alternate not in help_text
    # Formatting help must not remove the aliases from subsequent parsing.
    for flag in (declared, alternate):
        assert parser.parse_args([flag, "4"]).chunk_size == 4


def test_short_flags_and_positionals():
    parser = HyphenUnderscoreParser()
    parser.add_argument("input_path")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(["input", "--quiet", "-v"])
    assert vars(args) == {"input_path": "input", "quiet": True, "verbose": True}


def test_explicit_aliases_preserve_custom_destination():
    parser = HyphenUnderscoreParser()
    parser.add_argument("--model-type", "--model_type", dest="model", default="auto")
    assert parser.parse_args([]).model == "auto"
    for flag in ("--model-type", "--model_type"):
        assert parser.parse_args([flag, "train_py"]).model == "train_py"


@pytest.mark.parametrize("first, second", [("--a_b", "--a-b"), ("--a-b", "--a_b")])
def test_explicit_declarations_keep_separate_values(first, second):
    parser = HyphenUnderscoreParser()
    parser.add_argument(first, dest="first")
    parser.add_argument(second, dest="second")
    args = parser.parse_args([first, "one", second, "two"])
    assert vars(args) == {"first": "one", "second": "two"}


@pytest.mark.parametrize("declared", ["--batch-size", "--batch_size"])
def test_argument_group_flags_get_aliases(declared):
    parser = HyphenUnderscoreParser(prog="demo")
    group = parser.add_argument_group("Training")
    group.add_argument(declared, type=int, default=2)
    alternate = "--batch_size" if declared == "--batch-size" else "--batch-size"

    assert parser.parse_args([]).batch_size == 2
    help_text = parser.format_help()
    assert declared in help_text
    assert alternate not in help_text
    for flag in (declared, alternate):
        assert parser.parse_args([flag, "4"]).batch_size == 4


def test_mutually_exclusive_group_flags_get_aliases():
    parser = HyphenUnderscoreParser(prog="demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fast-mode", action="store_true")
    group.add_argument("--slow_mode", action="store_true")

    assert parser.parse_args(["--fast_mode"]).fast_mode
    assert parser.parse_args(["--slow-mode"]).slow_mode
    help_text = parser.format_help()
    assert "--fast-mode" in help_text and "--fast_mode" not in help_text
    assert "--slow_mode" in help_text and "--slow-mode" not in help_text
    # The aliases are the same actions, so exclusivity still applies across spellings.
    with pytest.raises(SystemExit):
        parser.parse_args(["--fast_mode", "--slow-mode"])


def test_group_nested_in_group_flags_get_aliases():
    parser = HyphenUnderscoreParser(prog="demo")
    outer = parser.add_argument_group("Outer")
    inner = outer.add_mutually_exclusive_group()
    inner.add_argument("--fast-mode", action="store_true")
    inner.add_argument("--slow-mode", action="store_true")

    assert parser.parse_args(["--fast_mode"]).fast_mode
    with pytest.raises(SystemExit):
        parser.parse_args(["--fast_mode", "--slow_mode"])


@pytest.mark.parametrize("first, second", [("--a_b", "--a-b"), ("--a-b", "--a_b")])
def test_explicit_declarations_in_groups_keep_separate_values(first, second):
    # A name declared explicitly inside a group beats the alias another flag
    # derived for it, whichever order they are declared in.
    parser = HyphenUnderscoreParser()
    group = parser.add_argument_group("Group")
    group.add_argument(first, dest="first")
    group.add_argument(second, dest="second")
    args = parser.parse_args([first, "one", second, "two"])
    assert vars(args) == {"first": "one", "second": "two"}


@pytest.mark.parametrize("first, second", [("--a_b", "--a-b"), ("--a-b", "--a_b")])
def test_explicit_group_declaration_beats_top_level_alias(first, second):
    parser = HyphenUnderscoreParser()
    parser.add_argument(first, dest="first")
    parser.add_argument_group("Group").add_argument(second, dest="second")
    args = parser.parse_args([first, "one", second, "two"])
    assert vars(args) == {"first": "one", "second": "two"}


def test_caller_formatter_keeps_alias_hiding():

    parser = HyphenUnderscoreParser(
        prog="demo", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--chunk_size", type=int, default=8, help="chunk size")
    parser.add_argument_group("Group").add_argument(
        "--batch-size", type=int, default=2, help="batch size")

    help_text = parser.format_help()
    # Declared spellings and defaults show; derived spellings stay hidden.
    assert "--chunk_size" in help_text and "--chunk-size" not in help_text
    assert "--batch-size" in help_text and "--batch_size" not in help_text
    assert "(default: 8)" in help_text
    assert parser.parse_args(["--chunk-size", "4", "--batch_size", "3"]).batch_size == 3


def test_raw_text_formatter_keeps_alias_hiding():

    parser = HyphenUnderscoreParser(
        prog="demo", formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--chunk_size", type=int, default=8, help="line one\nline two")

    help_text = parser.format_help()
    assert "--chunk-size" not in help_text
    assert "line one\n" in help_text
