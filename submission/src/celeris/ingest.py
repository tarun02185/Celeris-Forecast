"""Read ZIP members without extraction, preserving original field strings."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
from zipfile import ZipFile

import pandas as pd

from .contracts import months, numeric

REQUIRED = {"train", "test", "sku_master", "macro_indicators", "inventory_stockouts", "events_calendar", "sample_submission"}


def read_inputs(archive):
    frames, sources, profiles = {}, [], {}
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            if not member.filename.lower().endswith(".csv"):
                continue
            name = PurePosixPath(member.filename).stem
            if name not in REQUIRED or name in frames or member.file_size > 512_000_000:
                raise ValueError(f"Unexpected, duplicate or oversized input: {member.filename}")
            data = zipped.read(member)
            frame = pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False)
            frames[name] = frame
            sources.append({"source_file_id": name, "member_path": member.filename,
                            "sha256": sha256(data).hexdigest(), "row_count": len(frame),
                            "columns_json": json.dumps(list(frame.columns))})
            profiles[name] = {"rows": len(frame), "columns": list(frame.columns),
                              "blank_cells": (frame == "").sum().to_dict(),
                              "distinct_values": frame.nunique().to_dict(),
                              "exact_duplicate_excess": int(frame.duplicated().sum()), "fields": {}}
            for column in frame:
                values = numeric(frame[column])
                field = {"storage_type": "original_string", "numeric_count": int(values.notna().sum()),
                         "negative_count": int(values.lt(0).sum()), "zero_count": int(values.eq(0).sum()),
                         "numeric_min": float(values.min()) if values.notna().any() else None,
                         "numeric_max": float(values.max()) if values.notna().any() else None}
                if column == "Date" or column.endswith("_Date"):
                    dates = months(frame[column])
                    field.update({"parsed_month_count": int(dates.notna().sum()),
                                  "unparsed_nonblank_count": int((dates.isna() & frame[column].ne("")).sum()),
                                  "month_min": dates.min().strftime("%Y-%m") if dates.notna().any() else None,
                                  "month_max": dates.max().strftime("%Y-%m") if dates.notna().any() else None})
                profiles[name]["fields"][column] = field
            if "Record_ID" in frame:
                profiles[name]["repeated_record_id_excess"] = int(frame.Record_ID.duplicated().sum())
    if set(frames) != REQUIRED:
        raise ValueError(f"Missing inputs: {REQUIRED - set(frames)}")
    return frames, pd.DataFrame(sources), profiles


def raw_records(frames, dispositions):
    rows = []
    for name, frame in frames.items():
        columns = list(frame.columns)
        for ordinal, values in enumerate(frame.itertuples(index=False, name=None), 1):
            payload = dict(zip(columns, values))
            rows.append({"source_file_id": name, "source_row": ordinal,
                         "record_id": payload.get("Record_ID"),
                         "load_timestamp": payload.get("Load_Timestamp"),
                         "raw_payload": json.dumps(payload, ensure_ascii=False),
                         "disposition": dispositions.get((name, ordinal), "retained")})
    return pd.DataFrame(rows)
