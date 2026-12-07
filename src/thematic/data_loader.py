"""
Load qualitative data and split it into segments (units of analysis).

Supported inputs
* CSV / XLSX: one row = one segment (choose text column, optional id/participant columns)
* TXT / MD / DOCX: transcripts, segmented by paragraph, by speaker turn, by
  word-window, or kept whole.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Iterable, Literal, Optional

import pandas as pd

from .schemas import Segment

SegmentMode = Literal["paragraph", "speaker_turn", "word_window", "whole"]


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_text_file(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".docx":
        import docx  # python-docx

        doc = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in doc.paragraphs)
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {name}")


def read_table(name: str, data: bytes) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(data))
    return pd.read_csv(io.BytesIO(data))


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
SPEAKER_RE = re.compile(r"^\s*([A-Z][\w .-]{0,30}|P\d+|I|R|Interviewer|Participant)\s*:\s*", re.M)


def split_text(text: str, mode: SegmentMode = "paragraph", window: int = 250,
               overlap: int = 0, min_words: int = 5,
               skip_speakers: Iterable[str] = ("Interviewer", "I")) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    if mode == "whole":
        parts = [text]
    elif mode == "paragraph":
        parts = [p.strip() for p in re.split(r"\n\s*\n", text)]
    elif mode == "speaker_turn":
        parts = []
        matches = list(SPEAKER_RE.finditer(text))
        if not matches:
            parts = [p.strip() for p in re.split(r"\n\s*\n", text)]
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            speaker = m.group(1).strip()
            if speaker in set(skip_speakers):
                continue  # keep only participant talk
            parts.append(text[m.end():end].strip())
    elif mode == "word_window":
        words = text.split()
        step = max(1, window - overlap)
        parts = [" ".join(words[i:i + window]) for i in range(0, len(words), step)]
    else:
        raise ValueError(mode)
    return [p for p in parts if len(p.split()) >= min_words]


def segments_from_texts(files: list[tuple[str, bytes]], mode: SegmentMode = "paragraph",
                        window: int = 250, overlap: int = 0, min_words: int = 5) -> list[Segment]:
    segs: list[Segment] = []
    for name, data in files:
        text = read_text_file(name, data)
        participant = Path(name).stem
        for i, part in enumerate(split_text(text, mode, window, overlap, min_words)):
            segs.append(Segment(
                segment_id="",
                text=part,
                source=name,
                participant_id=participant,
                metadata={"position": i},
            ))
    return _number(segs)


def segments_from_table(df: pd.DataFrame, text_col: str, id_col: Optional[str] = None,
                        participant_col: Optional[str] = None, source: str = "",
                        min_words: int = 1) -> list[Segment]:
    segs: list[Segment] = []
    meta_cols = [c for c in df.columns if c not in {text_col, id_col, participant_col}]
    for idx, row in df.iterrows():
        txt = row.get(text_col)
        if pd.isna(txt) or len(str(txt).split()) < min_words:
            continue
        segs.append(Segment(
            segment_id=str(row[id_col]) if id_col else "",
            text=str(txt).strip(),
            source=source,
            participant_id=None if not participant_col or pd.isna(row[participant_col])
            else str(row[participant_col]),
            metadata={"row": int(idx), **{c: _jsonable(row[c]) for c in meta_cols}},
        ))
    return segs if id_col else _number(segs)


def _number(segs: list[Segment]) -> list[Segment]:
    for i, s in enumerate(segs, 1):
        s.segment_id = f"S{i:04d}"
    return segs


def _jsonable(v):
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v if isinstance(v, (int, float, bool)) else str(v)


def dataset_fingerprint(segments: list[Segment]) -> str:
    h = hashlib.sha256()
    for s in segments:
        h.update(s.segment_id.encode())
        h.update(b"\x00")
        h.update(s.text.encode())
        h.update(b"\x01")
    return h.hexdigest()
