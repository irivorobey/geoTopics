"""UNCTAD-based Global North / Global South classification (ISO alpha-2 codes).

There is deliberately no ``SOUTH`` set: the Global South is defined as every
country that is not in ``NORTH`` (including codes missing from any lookup).
"""

import numpy as np
import pandas as pd

N_AMERICA = {"US", "CA", "BM", "GL", "PM"}
EU27 = {"AT","BE","BG","HR","CY","CZ","DK","EE","FI","FR","DE","GR","HU","IE",
        "IT","LV","LT","LU","MT","NL","PL","PT","RO","SK","SI","ES","SE"}
EU_OTHER = {"GB","IS","NO","CH","LI","MC","AD","SM","VA","GI","GG","JE","IM",
            "FO","AX","SJ"}
EU_AMBIG = {"RU","BY","UA","MD","AL","BA","ME","MK","RS","XK"}   # ambiguous European countries, counted as North
APAC = {"JP","KR","IL","AU","NZ"}

NORTH = N_AMERICA | EU27 | EU_OTHER | APAC | EU_AMBIG

NORTH_LABEL = "Global North"
SOUTH_LABEL = "Global South"


def is_north(code, north=NORTH):
    """True if the ISO alpha-2 ``code`` belongs to the Global North."""
    return code in north


def group_of(code, north=NORTH):
    """'Global North' or 'Global South' for one ISO alpha-2 code."""
    return NORTH_LABEL if code in north else SOUTH_LABEL


def group_labels(codes, north=NORTH):
    """Vectorised :func:`group_of` for any array-like / Index / Series of codes."""
    return np.where(pd.Index(codes).isin(north), NORTH_LABEL, SOUTH_LABEL)
