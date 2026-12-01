"""The two MuViS converters the paper's test cases are built with, as forked.

Upstream converts every dataset into fixed-length windows paired with a scalar target and writes
them as `.ts` files. Nowcasting needs whole recordings instead, so the fork keeps upstream's
reading and cleaning and changes only what is written:

  REVSConverter              each contiguous above-threshold interval of an outing, kept whole as
                             one CSV of eight channels, rather than cut into 20-step windows
  BeijingPMQualityConverter  the cleaned windows as a pickled DataFrame and a label array, rather
                             than re-serialised as `.ts`

Everything else in upstream's module -- the other datasets' converters, the windowing and the
`.ts` writers -- is dropped. What is kept is upstream's code as of commit b9394f4, with the
changes marked `fork:`.
"""

from abc import ABC, abstractmethod
from pathlib import Path
import logging
from typing import List, Tuple, Dict, Any

import pandas as pd
import numpy as np
from tqdm import tqdm

from muvis.utils.ts import load_from_tsfile_to_dataframe

class BaseConverter(ABC):
    def __init__(self, raw_dir: str, output_dir: str):
        self.raw_dir = Path(raw_dir)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def load_raw(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Logic to load specific file formats (.mat, .ts, .csv).
        Must return:
           1. A tuple of lists: (test_cases, train_cases) or just a list of all cases
           2. Metadata dictionary
        """
        pass

    # fork: upstream's `run`, which windows the cases and writes them as `.ts`, is dropped; each
    # converter below defines its own.
    @abstractmethod
    def run(self):
        pass


class REVSConverter(BaseConverter):
    # fork: the channels written per recording -- the driver inputs and the vehicle states, the
    # target `vyCG` last -- and the shortest interval kept, which lets every recording supply a
    # 1200-step reference context with headroom.
    export_columns = ["handwheelAngle", "throttle", "brake", "vxCG", "axCG", "ayCG", "yawRate", "vyCG"]
    min_segment_length = 1500

    def __init__(self,
                 raw_dir: str,
                 output_dir: str,
                 target_column: str = "vyCG",
                 resampling_interval: str = "50ms"):
        super().__init__(raw_dir, output_dir)

        self.feature_columns = [
            "handwheelAngle", "throttle", "brake", "vxCG", "axCG", "ayCG",
            "yawRate", "rollRate", "pitchRate", "rollAngle", "pitchAngle",
            "chassisAccelFL", "chassisAccelFR", "chassisAccelRL", "chassisAccelRR",
            "wheelAccelFL", "wheelAccelFR", "wheelAccelRL", "wheelAccelRR",
            "deflectionFL", "deflectionFR", "deflectionRR",
        ]
        self.target_column = target_column
        self.resampling_interval = resampling_interval

        self.csvs_to_exclude = {
            "20140221_02_01_03_250lm.csv",
            "20140221_04_01_03_250lm.csv",
            "20140221_03_01_03_250lm.csv",
            "20130817_01_01_02_grandsport.csv"
        }

    def load_raw(self) -> List[Path]:
        # fork: the outings to convert, rather than their windows
        csv_paths = sorted(self.raw_dir.glob("**/*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"No CSV files found in {self.raw_dir}")
        return [path for path in csv_paths if path.name not in self.csvs_to_exclude]

    def run(self) -> List[Path]:
        """Write every retained interval of every retained outing; return the files written."""
        written = []
        for path in tqdm(self.load_raw(), desc=f"Processing REVS {self.raw_dir.name}"):
            written.extend(self._export_segments(path))
        return written

    def _load_csv(self, path: Path) -> pd.DataFrame:
        """One outing, resampled. Upstream's `_process_single_csv` up to its speed filter."""
        # Detect year
        year = None
        if "2013" in path.name: year = 2013
        elif "2014" in path.name: year = 2014

        # Read CSV
        df = pd.read_csv(path, skiprows=10, header=[0, 1], encoding="unicode_escape", sep=",")
        df.columns = df.columns.droplevel(-1)

        # Filter cols
        available_cols = [c for c in self.feature_columns + [self.target_column, "time"] if c in df.columns]
        df = df[available_cols]

        # Resample
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.set_index("time").resample(self.resampling_interval).first()
        df = df.reset_index(drop=True)

        # 2013 Sign Correction
        if year == 2013:
            for col in ["chassisAccelRL", "chassisAccelRR"]:
                if col in df.columns:
                    df[col] *= -1
        return df

    def _export_segments(self, path: Path) -> List[Path]:
        df = self._load_csv(path)

        # Filter sequences by speed condition
        mask = df["vxCG"] >= 3
        # Group continuous segments where mask is True
        segment_ids = (mask != mask.shift()).cumsum()

        # fork: each interval is written whole, named by its position among all of the outing's
        # intervals -- above and below the threshold alike -- so a name identifies one interval
        written = []
        for seg_idx, (_, segment) in enumerate(df.groupby(segment_ids)):
            # Check if this group is valid (mask is true)
            if not mask.loc[segment.index[0]]:
                continue

            if len(segment) < self.min_segment_length:
                continue

            target = self.output_dir / f"{path.stem}_seg{seg_idx}.csv"
            segment[[c for c in self.export_columns if c in segment.columns]].to_csv(target, index=False)
            logging.info(f"[{path.stem}] segment {seg_idx}: {len(segment)} rows")
            written.append(target)
        return written


class BeijingPMQualityConverter(BaseConverter):
    """
    Cleaner/Converter for Beijing PM datasets.
    Note: This class overrides the typical load_raw flow because it cleans existing .ts files
    rather than converting raw CSV/Mat/etc files.
    """
    def load_raw(self):
        return [], {}

    def run(self):
        """Override run to execute custom cleaning pipeline."""
        self.clean_data()

    def clean_data(self):
        train_file = self.raw_dir / f"{self.raw_dir.name}_TRAIN.ts"
        test_file  = self.raw_dir / f"{self.raw_dir.name}_TEST.ts"

        for file in [train_file, test_file]:
            # fork: a missing split is an error rather than a warning, since the caller needs both
            if not file.exists():
                raise FileNotFoundError(f"File not found: {file}")

            problem_name = "train" if "TRAIN" in file.name else "test"
            logging.debug(f"Cleaning {file.name} ...")

            X, y = load_from_tsfile_to_dataframe(str(file))

            # Interpolate and fill NaNs safely (feature-wise)
            logging.debug("Interpolating missing values in feature dimensions...")
            for col in X.columns:
                for i in range(len(X)):
                    val = X.iat[i, X.columns.get_loc(col)]
                    if isinstance(val, pd.Series):
                        X.iat[i, X.columns.get_loc(col)] = val.interpolate(method="linear").bfill().ffill()

            # fork: written as a pickled DataFrame and a label array, not re-serialised as `.ts`
            X.to_pickle(self.output_dir / f"{problem_name}_features.pkl")
            np.save(self.output_dir / f"{problem_name}_labels.npy", y)

            logging.debug(f"Cleaned file saved to {self.output_dir}")
