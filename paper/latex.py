"""Turning a table of numbers into the manuscript's LaTeX.

Numbers are formatted into siunitx `S` columns so that emphasised cells stay aligned on the
decimal point -- an `r` column aligns right edges, so the wider digits of a bold cell shift the
number out of line with its neighbours. Emphasis is decided on the unrounded values, so a row that
merely prints the same figure as the best one is not marked; `ties` reports those, since they are
the cells a reader is most likely to think were missed.
"""

import pandas as pd


def best_per_column(frame):
    """{column: index of the smallest unrounded value}."""
    return {column: frame[column].dropna().idxmin() for column in frame.columns}


def cell(value, emphasise, decimals):
    if pd.isna(value):
        return "{--}"
    text = f"{value:.{decimals}f}"
    return r"\bfseries " + text if emphasise else text


def ties(frame, decimals):
    """Cells that print the best value without being the best."""
    found = []
    for column, winner in best_per_column(frame).items():
        shown = f"{frame.loc[winner, column]:.{decimals}f}"
        found += [(column, index) for index, value in frame[column].dropna().items()
                  if index != winner and f"{value:.{decimals}f}" == shown]
    return found


def tabular(column_spec, header_lines, body_lines):
    """Assemble a tabular environment from its parts."""
    return "\n".join([rf"\begin{{tabular}}{{{column_spec}}}", r"\toprule",
                      *header_lines, r"\midrule", *body_lines, r"\bottomrule",
                      r"\end{tabular}"])
