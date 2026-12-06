"""Verify RoPE Nsight Systems captures and export per-invocation and comparison tables."""

from reproduction import require_work_copy

import argparse
import os
import csv
import sqlite3
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


REPORT_DIR = Path(__file__).parent / "results" / "profiling" / "rope_nsys"
LAYOUT_BACKENDS = {
    "bhsd": ("inductor", "liger", "ai_claude"),
    "bshd": ("inductor", "liger", "liger_preserve", "ai_claude"),
}
INVOCATIONS = 5


def inspect_report(report, database):
    with sqlite3.connect(database) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "TARGET_INFO_GPU"}
        if not required <= tables:
            diagnostics = db.execute("SELECT text FROM DIAGNOSTIC_EVENT WHERE severity >= 2").fetchall()
            raise ValueError(f"{report.name}: missing {required - tables}. Diagnostics: {diagnostics}")
        devices = dict(db.execute("SELECT id, name FROM TARGET_INFO_GPU"))
        ranges = db.execute("""
            SELECT e.start, e.end, e.globalTid, coalesce(e.text, s.value)
            FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
            WHERE coalesce(e.text, s.value) LIKE 'rope/%' ORDER BY e.start
        """).fetchall()
        kernels = db.execute("""
            SELECT k.start, k.end, k.deviceId, k.streamId, k.correlationId, s.value, d.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
            JOIN StringIds d ON k.demangledName = d.id
            ORDER BY k.start
        """).fetchall()
        apis = []
        for api in ("RUNTIME", "DRIVER"):
            table = f"CUPTI_ACTIVITY_KIND_{api}"
            if table in tables:
                apis.extend(db.execute(f"""
                    SELECT a.start, a.end, a.globalTid, a.correlationId, s.value
                    FROM {table} a JOIN StringIds s ON a.nameId = s.id
                    WHERE s.value LIKE '%Launch%Kernel%' OR s.value LIKE '%Memcpy%'
                """))
        copies = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            copies = db.execute("""
                SELECT start, end, deviceId, streamId, correlationId, bytes, copyKind
                FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start
            """).fetchall()
        if "CUPTI_ACTIVITY_KIND_MEMSET" in tables and db.execute(
            "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMSET"
        ).fetchone()[0]:
            raise ValueError(f"{report.name}: unexpected GPU memory initialization")

    workload, layout, backend = report.stem.split("_", 2)
    if [r[3] for r in ranges] != [
        f"rope/{workload}/{layout}/{backend}/{i}" for i in range(1, INVOCATIONS + 1)
    ]:
        raise ValueError(f"{report.name}: unexpected NVTX ranges {ranges}")
    if copies and (backend != "liger_preserve" or any(copy[6] != 8 for copy in copies)):
        raise ValueError(f"{report.name}: unexpected CUDA memory copies")
    if not kernels or any(not devices.get(event[2], "").endswith("RTX 3090") for event in (*kernels, *copies)):
        raise ValueError(f"{report.name}: missing GPU kernels or unexpected execution device")

    events = []
    invocations = []
    matched_kernels = []
    matched_copies = []
    for index, (start, end, tid, _) in enumerate(ranges, start=1):
        launch_apis = sorted(api for api in apis if api[2] == tid and start <= api[0] <= end)
        by_correlation = defaultdict(list)
        for api in launch_apis:
            by_correlation[api[3]].append(api)
        launched = [kernel for kernel in kernels if kernel[4] in by_correlation]
        copied = [copy for copy in copies if copy[4] in by_correlation]
        if not launched or len({event[3] for event in (*launched, *copied)}) != 1:
            raise ValueError(f"{report.name}: missing launches or multiple GPU streams in invocation {index}")
        matched_kernels.extend(launched)
        matched_copies.extend(copied)
        labels = {"workload": workload, "layout": layout, "backend": backend, "invocation": index}
        by_kind = {
            "gpu_kernel": [], "gpu_memcpy": [], "cuda_launch": [], "cuda_memcpy": [], "gpu_gap": [],
        }

        copy_total = 0.0

        def add_event(kind, name, event_start, event_end, correlation=None, detail="", role="", byte_count=None):
            duration = (event_end - event_start) / 1000
            events.append({
                **labels, "kind": kind, "ordinal": len(by_kind[kind]) + 1, "name": name,
                "start_ns": event_start, "end_ns": event_end, "duration_us": duration,
                "correlation_id": correlation,
                "detail": detail, "role": role, "bytes": byte_count,
            })
            by_kind[kind].append((name, duration))

        kernel_ids = {kernel[4] for kernel in launched}
        copy_ids = {copy[4] for copy in copied}
        for api_start, api_end, _, correlation, name in launch_apis:
            if correlation in kernel_ids:
                add_event("cuda_launch", name, api_start, api_end, correlation)
            elif correlation in copy_ids:
                add_event("cuda_memcpy", name, api_start, api_end, correlation)
        activities = [
            (a, b, c, "gpu_kernel", name, detail, "layout conversion" if "copy_kernel" in detail else "rotation", None)
            for a, b, _, _, c, name, detail in launched
        ] + [
            (a, b, c, "gpu_memcpy", "Device-to-device memcpy", "", "preservation clone", size)
            for a, b, _, _, c, size, _ in copied
        ]
        activities.sort()
        first_start = last_end = activities[0][0]
        for event_start, event_end, correlation, kind, name, detail, role, size in activities:
            if event_start > last_end:
                add_event("gpu_gap", name, last_end, event_start)
            if role == "layout conversion":
                copy_total += (event_end - event_start) / 1000
            add_event(kind, name, event_start, event_end, correlation, detail, role, size)
            last_end = max(last_end, event_end)
        invocations.append({
            **labels, "kernel_count": len(launched), "gpu_memcpy_count": len(copied),
            "gpu_kernel_total_us": sum(d for _, d in by_kind["gpu_kernel"]),
            "gpu_memcpy_total_us": sum(d for _, d in by_kind["gpu_memcpy"]),
            "gpu_span_us": (last_end - first_start) / 1000,
            "inter_activity_gap_us": sum(d for _, d in by_kind["gpu_gap"]),
            "launch_api_total_us": sum(d for _, d in by_kind["cuda_launch"]),
            "memcpy_api_total_us": sum(d for _, d in by_kind["cuda_memcpy"]),
            "copy_kernel_total_us": copy_total,
            "events": by_kind,
        })
    if sorted(matched_kernels) != sorted(kernels) or sorted(matched_copies) != sorted(copies):
        raise ValueError(f"{report.name}: GPU activities were lost, duplicated, or occurred outside operator ranges")
    return events, invocations


def summarize(invocations):
    row = {key: invocations[0][key] for key in ("workload", "layout", "backend")}
    for key in (
        "kernel_count", "gpu_memcpy_count", "gpu_kernel_total_us", "gpu_memcpy_total_us", "gpu_span_us",
        "inter_activity_gap_us", "launch_api_total_us", "memcpy_api_total_us", "copy_kernel_total_us",
    ):
        row[key] = statistics.median(invocation[key] for invocation in invocations)
    for kind in ("gpu_kernel", "gpu_memcpy", "cuda_launch", "cuda_memcpy"):
        by_index = zip(*(invocation["events"][kind] for invocation in invocations), strict=True)
        sequence = []
        for position in by_index:
            names, durations = zip(*position)
            if len(set(names)) != 1:
                raise ValueError(f"Inconsistent {kind} order for {row}")
            sequence.append(f"{names[0]} ({statistics.median(durations):.3f} µs)")
        row[f"{kind}_sequence"] = " + ".join(sequence)
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Verify and summarize only medium captures.")
    parser.add_argument("--nsys", default=os.environ.get("NSYS_BIN", "nsys"), help="Nsight Systems executable used for export.")
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get("NSYS_OUTPUT_DIR", REPORT_DIR)))
    args = parser.parse_args()
    require_work_copy(args.dir)
    workloads = ("medium",) if args.pilot else ("small", "medium", "large")
    events, invocations, comparison = [], [], []
    with tempfile.TemporaryDirectory(prefix="rope-nsys-") as temporary:
        for workload in workloads:
            for layout, backends in LAYOUT_BACKENDS.items():
                for backend in backends:
                    name = f"{workload}_{layout}_{backend}"
                    report = args.dir / f"{name}.nsys-rep"
                    database = Path(temporary) / f"{name}.sqlite"
                    exported = subprocess.run(
                        [args.nsys, "export", "--type=sqlite", f"--output={database}", str(report)],
                        capture_output=True, text=True,
                    )
                    if exported.returncode:
                        raise RuntimeError(f"Export failed for {report.name}: {exported.stderr}")
                    trace_events, trace_invocations = inspect_report(report, database)
                    events.extend(trace_events)
                    invocations.extend(trace_invocations)
                    comparison.append(summarize(trace_invocations))
    suffix = "_pilot" if args.pilot else ""
    write_csv(args.dir / f"events{suffix}.csv", events)
    write_csv(args.dir / f"invocations{suffix}.csv", [{k: v for k, v in row.items() if k != "events"} for row in invocations])
    write_csv(args.dir / f"comparison{suffix}.csv", comparison)
    print(f"Verified {len(comparison)} reports and {len(invocations)} invocations on RTX 3090.")


if __name__ == "__main__":
    main()
