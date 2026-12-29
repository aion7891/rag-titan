"""
Read `--mix` and `--styles` of `rag-titan golden`: shares written as name=number pairs.

    parse_shares("fact=3, multi_hop=2", TYPE_MIX, "--mix")     # {"fact": 3.0, "multi_hop": 2.0}
    parse_shares("none", STYLE_MIX, "--styles", allow_none=True)  # None: natural questions only

The numbers are shares, not counts: "fact=3,multi_hop=1" means three fact questions for each
multi-hop one, whatever --size is. A name may appear once.
"""


def parse_shares(text, known, option, allow_none=False):
    """
    Return {name: share} from "name=number,name=number", or None for "none".

    Raises ValueError with the option's name for an unknown name, a bad number or a repeat.

    Args:
        text: what was typed after the option.
        known: the names that may be given (a dict or list).
        option: the option's name, for the error messages.
        allow_none: True when "none" turns the option off.
    """
    text = (text or "").strip()
    if allow_none and text.lower() == "none":
        return None
    shares = {}
    for part in [part.strip() for part in text.split(",") if part.strip()]:
        name, equals, number = part.partition("=")
        name = name.strip()
        if not equals or not name:
            raise ValueError(f"{option}: write name=number pairs, e.g. "
                             f"{_example(known)}; got {part!r}")
        if name not in known:
            raise ValueError(f"{option}: unknown name {name!r}; use {', '.join(sorted(known))}")
        if name in shares:
            raise ValueError(f"{option}: {name!r} is given twice")
        shares[name] = _number(number, option, name)
    if not shares or sum(shares.values()) <= 0:
        raise ValueError(f"{option}: give at least one share above 0, e.g. {_example(known)}")
    return shares


def _number(text, option, name):
    """A share: a number of 0 or more."""
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{option}: the share of {name!r} must be a number, got "
                         f"{text.strip()!r}") from None
    if not value >= 0 or value == float("inf"):
        raise ValueError(f"{option}: the share of {name!r} must be 0 or more, got {text.strip()}")
    return value


def _example(known):
    """An example value with the first two known names."""
    names = list(known)[:2]
    return ",".join(f"{name}={number}" for name, number in zip(names, (3, 1)))
