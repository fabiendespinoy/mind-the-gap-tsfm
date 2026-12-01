"""Assembling a nowcasting input.

The model is shown a reference context drawn from another recording, then a run of all-NaN rows,
then the current context with the target channel withheld. The NaN run is a delimiter: it marks
the discontinuity between two windows that are not adjacent in time, which the models have no
other way to be told about.
"""

import numpy as np
import pandas as pd


def with_delimiter(reference, delimiter):
    """The reference context followed by `delimiter` all-NaN rows (none when it is 0)."""
    if delimiter <= 0:
        return reference
    blank = pd.DataFrame(np.nan, index=range(delimiter), columns=reference.columns)
    return pd.concat([reference, blank], ignore_index=True)
