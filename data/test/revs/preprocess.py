"""Revs preprocessing: each long, fast interval of an outing as one recording.

The source under `raw/` is the Revs Program Vehicle Dynamics Database, one directory per event as
the Stanford Digital Repository distributes it (see `README.md`), each holding one CSV per outing.

The conversion is the vendored MuViS fork's (`muvis/` at the repository root), run on each event
in turn. Per outing, it
  1. resamples to 20 Hz by keeping the first value of each channel in every 50 ms bin;
  2. skips the four outings MuViS excludes;
  3. splits the outing into contiguous intervals with longitudinal velocity vxCG >= 3 m/s;
  4. keeps each interval of at least 1500 steps whole, as one recording;
  5. writes the eight channels the test case uses, the target vyCG last.

The written files are numeric-only, without a timestamp column, named after the outing with the
interval's index appended:

    processed/  18 recordings, from 3 events

Usage (from anywhere; paths are relative to this file), in the `data` environment:
    python preprocess.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "processed")

EVENTS = ["2013_Targa_Sixty_Six", "2013_Monterey_Motorsports_Reunion", "2014_Targa_Sixty_Six"]

# The fork is vendored rather than installed, so it is imported from its directory.
sys.path.insert(0, os.path.join(REPO, "muvis", "src"))
from muvis.data_utils.converters import REVSConverter  # noqa: E402

total = 0
for event in EVENTS:
    written = REVSConverter(raw_dir=os.path.join(SRC, event), output_dir=OUT).run()
    print(f"{event}: {len(written)} recordings")
    total += len(written)

print(f"{total} recordings written to {OUT}")
