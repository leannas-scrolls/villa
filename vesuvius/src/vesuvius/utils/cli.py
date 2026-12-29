"""An ArgumentParser that accepts --foo-bar and --foo_bar interchangeably.

The CLIs in this repo used both conventions, and the split ran between stages of the same
pipeline: blend_logits took --chunk_size and --num_workers, while finalize_outputs took
--chunk-size and --num-workers for the same two parameters. predict was mixed internally
too. Whichever a user typed first, half the time they got "unrecognized arguments".

The declarations in models/run are now uniformly underscored, so this class is what keeps
the hyphenated spellings people already have in scripts and docs working, and what stops
the two conventions drifting apart again. Rather than hand-maintaining an alias on every
affected flag, it derives the alternate spelling automatically: any long option containing
'-' also answers to '_', and vice versa. Adding a flag later needs no thought.

    parser = HyphenUnderscoreParser(description=...)
    parser.add_argument('--chunk_size', ...)   # --chunk-size works too

Flags declared on argument groups (including mutually exclusive groups) get the same
treatment, so a CLI can organise its --help into sections without losing the aliases.

The auto-derived spellings are hidden from --help, so the help text still shows one
canonical name per flag rather than doubling in width. That hiding is composed with any
formatter_class the caller passes (e.g. ArgumentDefaultsHelpFormatter) instead of being
silently dropped by it.
"""

from __future__ import annotations

import argparse


def _alternate(option: str) -> str | None:
    """--foo-bar -> --foo_bar, --foo_bar -> --foo-bar, or None if there is nothing to swap."""
    if not option.startswith("--"):
        return None                      # short options: -v has no separator to swap
    body = option[2:]
    if "-" in body:
        alt = body.replace("-", "_")
    elif "_" in body:
        alt = body.replace("_", "-")
    else:
        return None
    return f"--{alt}"


class _HideAutoAliases(argparse.HelpFormatter):
    """Show only the spellings that were declared, not the derived ones."""

    def _format_action_invocation(self, action):
        auto = getattr(action, "_auto_aliases", ())
        if not auto:
            return super()._format_action_invocation(action)
        declared = [o for o in action.option_strings if o not in auto]
        # Swap in the declared-only list for the duration of the call; argparse reads
        # option_strings directly and there is no cleaner seam than this.
        original, action.option_strings = action.option_strings, declared
        try:
            return super()._format_action_invocation(action)
        finally:
            action.option_strings = original


_composed_formatters: dict[type, type] = {}


def _with_alias_hiding(formatter):
    """Return a formatter class that hides auto-aliases on top of ``formatter``.

    ``None`` (argparse's default) and formatters that already hide aliases pass
    through unchanged. Anything else is subclassed together with
    _HideAutoAliases, whose _format_action_invocation delegates to the caller's
    formatter via super(), so e.g. ArgumentDefaultsHelpFormatter still appends
    "(default: ...)" while the derived spellings stay hidden. Composed classes
    are cached so repeated parser construction reuses one class per formatter.
    """
    if formatter is None:
        return _HideAutoAliases
    if not isinstance(formatter, type) or issubclass(formatter, _HideAutoAliases):
        return formatter
    composed = _composed_formatters.get(formatter)
    if composed is None:
        composed = type(
            f"_HideAutoAliases{formatter.__name__}",
            (_HideAutoAliases, formatter),
            {"__module__": __name__},
        )
        _composed_formatters[formatter] = composed
    return composed


class _AliasedGroupMixin:
    """add_argument for argument groups, routed through the parser's alias logic.

    Stock argparse groups register flags directly on the shared container, which
    bypasses HyphenUnderscoreParser.add_argument entirely -- grouped flags got no
    alternate spelling. Groups created by the parser (or by another group) carry
    a reference back to it and delegate here instead.
    """

    _alias_parser = None

    def _bind(self, parser):
        self._alias_parser = parser
        return self

    def add_argument(self, *args, **kwargs):
        return self._alias_parser._add_aliased_argument(self, args, kwargs)

    def add_argument_group(self, *args, **kwargs):
        group = _AliasedArgumentGroup(self, *args, **kwargs)._bind(self._alias_parser)
        self._action_groups.append(group)
        return group

    def add_mutually_exclusive_group(self, **kwargs):
        group = _AliasedMutuallyExclusiveGroup(self, **kwargs)._bind(self._alias_parser)
        self._mutually_exclusive_groups.append(group)
        return group


class _AliasedArgumentGroup(_AliasedGroupMixin, argparse._ArgumentGroup):
    """An argument group whose flags answer to both separator spellings."""


class _AliasedMutuallyExclusiveGroup(_AliasedGroupMixin, argparse._MutuallyExclusiveGroup):
    """A mutually exclusive group whose flags answer to both separator spellings."""


class HyphenUnderscoreParser(argparse.ArgumentParser):
    """ArgumentParser that also answers to the opposite separator on every long option."""

    def __init__(self, *args, **kwargs):
        # Compose alias-hiding with the caller's formatter instead of letting an
        # explicit formatter_class silently replace it. formatter_class is the
        # sixth positional parameter of ArgumentParser.__init__.
        if "formatter_class" in kwargs:
            kwargs["formatter_class"] = _with_alias_hiding(kwargs["formatter_class"])
        elif len(args) > 5:
            args = args[:5] + (_with_alias_hiding(args[5]),) + args[6:]
        else:
            kwargs["formatter_class"] = _HideAutoAliases
        super().__init__(*args, **kwargs)

    def add_argument_group(self, *args, **kwargs):
        group = _AliasedArgumentGroup(self, *args, **kwargs)._bind(self)
        self._action_groups.append(group)
        return group

    def add_mutually_exclusive_group(self, **kwargs):
        group = _AliasedMutuallyExclusiveGroup(self, **kwargs)._bind(self)
        self._mutually_exclusive_groups.append(group)
        return group

    def _release_derived(self, option: str) -> None:
        """Give up a derived spelling so an explicit declaration can claim it.

        A declared name always beats a derived one. Without this, adding --a_b and then
        --a-b would fail: the first flag's auto-alias has already taken the second's real
        name, and argparse raises on the duplicate.
        """
        owner = self._option_string_actions.get(option)
        if owner is None or option not in getattr(owner, "_auto_aliases", ()):
            return
        owner.option_strings = [o for o in owner.option_strings if o != option]
        owner._auto_aliases = tuple(o for o in owner._auto_aliases if o != option)
        del self._option_string_actions[option]

    def add_argument(self, *args, **kwargs):
        return self._add_aliased_argument(self, args, kwargs)

    def _add_aliased_argument(self, container, args, kwargs):
        """Register a flag on ``container`` (the parser or one of its groups),
        deriving the alternate separator spelling for each long option."""
        for opt in args:
            if isinstance(opt, str) and opt.startswith("-"):
                self._release_derived(opt)

        extra = []
        for opt in args:
            alt = _alternate(opt) if isinstance(opt, str) else None
            # Skip anything already spoken for: a flag that declares both spellings
            # explicitly, or a name another flag has taken. Registering a duplicate
            # raises, and a CLI that will not construct is worse than a missing alias.
            if alt and alt not in args and alt not in extra \
                    and alt not in self._option_string_actions:
                extra.append(alt)
        action = argparse._ActionsContainer.add_argument(
            container, *args, *extra, **kwargs)
        if extra:
            action._auto_aliases = tuple(extra)
        return action
