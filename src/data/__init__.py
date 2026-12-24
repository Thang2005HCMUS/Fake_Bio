from .check_data import (
    build_subset_manifest,
    check_missing_files,
    check_singer_overlap,
    format_report,
    generate_report,
    summarize_records,
    write_protocol_file,
)
from .protocol import (
    DEFAULT_AUDIO_EXTENSIONS,
    VALID_PROTOCOLS,
    CtrSVDDRecord,
    filter_protocol_records,
    load_protocol,
    parse_label,
    resolve_audio_path,
)

__all__ = [
    "DEFAULT_AUDIO_EXTENSIONS",
    "VALID_PROTOCOLS",
    "CtrSVDDRecord",
    "parse_label",
    "load_protocol",
    "filter_protocol_records",
    "resolve_audio_path",
    "summarize_records",
    "check_singer_overlap",
    "check_missing_files",
    "build_subset_manifest",
    "write_protocol_file",
    "generate_report",
    "format_report",
]

# Import lười CtrSVDDDataset để check_data/protocol chạy được kể cả khi chưa cài torch
def __getattr__(name: str):
    if name == "CtrSVDDDataset":
        from .dataset import CtrSVDDDataset

        return CtrSVDDDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
