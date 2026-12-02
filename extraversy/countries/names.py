"""Display names for ISO alpha-2 country codes."""

import pycountry

SPECIAL = {"XK": "Kosovo", "TW": "Taiwan", "RU": "Russia", "KR": "South Korea",
           "IR": "Iran", "VN": "Vietnam", "TR": "Türkiye", "SY": "Syria",
           "BO": "Bolivia", "VE": "Venezuela", "TZ": "Tanzania", "MD": "Moldova",
           "LA": "Laos", "BN": "Brunei", "CD": "DR Congo", "PS": "Palestine",
           "HK": "Hong Kong", "MO": "Macao", "GB": "UK",
           "US": "US"}


def country_name(c):
    """Short display name for an ISO alpha-2 code; falls back to the code itself."""
    if c in SPECIAL:
        return SPECIAL[c]
    try:
        return pycountry.countries.get(alpha_2=c).name
    except AttributeError:
        return c
