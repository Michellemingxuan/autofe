"""Run an agent-written script in a subprocess, with a timeout and a guard.

The guard is a reading check, not a sandbox: it refuses scripts that reach for
files, the shell or dynamic imports, so the only data a script sees is what the
runner hands it (see ``agent._child``). That is what keeps two rules true -
valid and test never reach the agent, and an extra source only reaches a
feature through its confirmed point-in-time linkage.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

__all__ = ["CodeResult", "check_code", "check_loops", "run_code", "spark_available"]

_SPARK: bool | None = None


def spark_available() -> bool:
    """Whether pyspark is installed here. Without it, pandas is the only engine:
    Spark is not offered, and no message suggests it."""
    global _SPARK
    if _SPARK is None:
        _SPARK = importlib.util.find_spec("pyspark") is not None
    return _SPARK

_FORBIDDEN = [
    (r"\bread_(csv|parquet|json|excel|table|pickle|feather|sql)\b", "reads a file directly"),
    (r"\bspark\.read\b", "reads a file directly"),
    (r"\bopen\s*\(", "opens a file"),
    (r"^\s*(import|from)\s+(os|sys|subprocess|shutil|pathlib|glob|socket|requests|urllib)\b",
     "imports a module that reaches outside the script"),
    (r"\b(__import__|eval|exec|compile)\s*\(", "runs dynamic code"),
    (r"\bto_(csv|parquet|pickle)\s*\(|\.write\b", "writes a file"),
]


def check_code(code: str) -> str | None:
    """The first rule the script breaks, in words, or None - a script that does not
    parse first: it would fail as it starts, so it is refused before anything runs."""
    try:
        compile(code, "<script>", "exec")
    except SyntaxError as error:
        line = (error.text or "").strip()[:120]
        return (f"the script does not parse - {error.msg}, line {error.lineno}"
                + (f": `{line}`" if line else "")
                + ". Send the whole script again, its strings closed")
    for pattern, why in _FORBIDDEN:
        if re.search(pattern, code, flags=re.MULTILINE):
            return (f"the script {why} (`{pattern}`); use the frames it is given - "
                    "base, sources, raw - and nothing else")
    return None


# A loop over rows, ids or groups in Python: seconds on the screen rows, hours on
# the full data (millions of ids, each filtering whole frames). Refused before it
# runs in a feature, an aggregate or a linkage; a probe may loop - it only looks.
_ROW_LOOPS = [
    (r"\.(iterrows|itertuples|iteritems)\s*\(", "iterates over rows"),
    (r"\.apply\s*\((?:[^()]|\([^()]*\))*?\baxis\s*=\s*(?:1|['\"]columns['\"])",
     "applies a function row by row (apply(..., axis=1))"),
]
# What a `for` loops over that makes it a loop over rows, ids or groups.
_ROW_ITERABLE = re.compile(
    r"\.(index|values|array)\b|\.(unique|tolist|to_list|to_numpy|groupby|iterrows|itertuples)\s*\("
    r"|\brange\s*\(\s*len\s*\(|\bzip\s*\(|^\s*\w+\s*\[\s*['\"][^'\"]+['\"]\s*\]?\s*$")
_FOR = re.compile(r"\bfor\s+[\w\s,()]+?\s+in\s+([^:\]\n]+)")
_MODES_WITHOUT_LOOPS = ("feature", "aggregate", "linkage")


def check_loops(code: str) -> str | None:
    """A loop over rows, ids or groups, in words with its line, or None."""
    for number, line in enumerate(code.splitlines(), 1):
        text = line.split("#", 1)[0]
        why = next((w for pattern, w in _ROW_LOOPS if re.search(pattern, text)), None)
        if why is None:
            for iterable in _FOR.findall(text):
                if _ROW_ITERABLE.search(iterable.strip()):
                    why = "loops in Python over rows, ids or groups"
                    break
        if why:
            return (f"the script {why} - line {number}: `{line.strip()[:120]}`. On the full "
                    "data that is millions of passes, each scanning whole frames: hours, past "
                    "the time limit. Write it as whole-frame operations: merge the rows onto "
                    "the ids, filter by date, then one groupby(...).agg(...) - see 'No loops' "
                    "in the feature skill")
    return None


_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in ')


def brief_error(error: str | None) -> str | None:
    """A traceback cut to what the agent can act on: the lines of ITS script that
    led to the error, and the error itself. A full pandas traceback is mostly
    library frames - fed back whole, the agent reasons from the noise."""
    if not error or "Traceback" not in error:
        return error
    rows = error.splitlines()
    lines = []
    for i, row in enumerate(rows):
        match = _FRAME.match(row)
        if match and re.search(r"/code/[^/]+\.py$", match.group(1)):   # the agent's own script
            source = rows[i + 1].strip() if i + 1 < len(rows) and not _FRAME.match(rows[i + 1]) else ""
            lines.append(f"line {match.group(2)}: {source}")
    # The error itself: from its "SomeError:" line to the end - a message may span
    # lines - cut to its start when it is long (a KeyError can list thousands of ids).
    rows = [row for row in rows if row.strip()]
    start = max((i for i, row in enumerate(rows) if _ERROR_HEAD.match(row)), default=len(rows) - 1)
    last = " ".join(row.strip() for row in rows[start:])
    if len(last) > ERROR_CHARS:
        cut = len(last) - ERROR_CHARS
        last = f"{last[:ERROR_CHARS - 100]} … ({cut:,} characters) … {last[-100:]}"
    return "\n".join([*lines, last])


ERROR_CHARS = 400
_ERROR_HEAD = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Warning|Interrupt|Exit)\b")

# Mistakes the agent makes again and again, by what the error says: the fix in a line.
_PITFALLS = [
    (re.compile(r"KeyError: '(as_of|id|event_dt|customer_id)'"),
     "Merging two frames that both carry `{0}` renames it `{0}_x` / `{0}_y`. Merge on it too - "
     "e.g. on=['id', 'as_of', 'event_dt'] for two monthly aggregates - or drop it from one side "
     "first."),
    (re.compile(r"Columns not found: (False|True)"),
     "`groupby(...)[mask]` takes a column name, not a boolean Series. Count rows that meet a "
     "condition with df.assign(hit=mask).groupby('id')['hit'].sum()."),
    (re.compile(r"incompatible index of inserted column"),
     "A groupby().apply() result is indexed by the group: to put a per-row result back on the "
     "frame use groupby(...)[col].transform(...); for one value per id, aggregate and map it "
     "onto base by id."),
    (re.compile(r"""\[(?:'[^'()]+'(?:, )?)+\] not in index|are in the \[columns\]"""),
     "A column the frame does not have - `frames` lists the columns each frame has."),
    (re.compile(r"not in index|are in the \[index\]"),
     "Some keys are not in the frame's index - .loc[...] on keys that may be missing fails. Use "
     "a merge (how='left') or .reindex(...) instead of .loc with a list."),
    (re.compile(r"`n` argument must be an integer"),
     "Date offsets take one integer, not a column. For months between two dates use "
     "(a.dt.year - b.dt.year) * 12 + (a.dt.month - b.dt.month)."),
    (re.compile(r"Cannot cast DatetimeArray to dtype datetime64\[M\]"),
     "pandas has no month dtype: use s.dt.to_period('M') for the month, or "
     "s.dt.to_period('M').dt.to_timestamp() for its first day."),
    (re.compile(r"Can only use \.dt accessor"),
     "The column is not a datetime - pd.to_datetime(...) it first."),
]


def pitfall(error: str | None) -> str | None:
    """The fix for a mistake the error shows to be a known one, or None."""
    for pattern, fix in _PITFALLS:
        if error and (m := pattern.search(error)):
            return fix.format(*m.groups())
    return None


@dataclass
class CodeResult:
    ok: bool
    mode: str
    stdout: str = ""
    error: str | None = None
    result: dict[str, Any] | None = None
    feature: str | None = None
    elapsed_s: float = 0.0
    peak_mb: float | None = None              # the script's data, above the interpreter
    setup_s: float = 0.0                      # starting the engine, before the script
    out_path: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def short_error(self) -> str | None:
        return brief_error(self.error)

    def for_agent(self) -> dict[str, Any]:
        out = {"ok": self.ok, "elapsed_s": self.elapsed_s}
        for key in ("stdout", "short_error", "result", "feature"):
            value = getattr(self, key)
            if value:
                out["error" if key == "short_error" else key] = value
        if not self.ok and (fix := pitfall(self.error)):
            out["fix"] = fix
        out.update(self.extras)
        return out


def run_code(code: str, mode: str, *, workdir: Path, engine: str, id_col: str,
             base_path: Path, sources: dict[str, str] | None = None,
             raw: dict[str, str] | None = None, source: str | None = None,
             timeout_s: float = 600.0, tag: str = "code",
             probe_rows: int | None = None,
             spark_conf: dict[str, str] | None = None,
             options: dict[str, Any] | None = None,
             should_stop: Callable[[], bool] | None = None) -> CodeResult:
    """Write the script, run it in a child process, and read back what happened."""
    problem = check_code(code) or (check_loops(code) if mode in _MODES_WITHOUT_LOOPS else None)
    if problem:
        return CodeResult(ok=False, mode=mode, error=problem)
    if engine == "spark" and not spark_available():
        return CodeResult(ok=False, mode=mode, error=(
            "this script is for the spark engine, and pyspark is not installed here - "
            "it must be written for pandas (a linkage file: its `# engine: spark` line)"))

    workdir.mkdir(parents=True, exist_ok=True)
    code_path = workdir / f"{tag}.py"
    code_path.write_text(code)
    out_path = workdir / f"{tag}.parquet"
    result_path = workdir / f"{tag}.result.json"
    spec = {"engine": engine, "mode": mode, "id_col": id_col,
            "code_path": str(code_path), "base_path": str(base_path),
            "sources": sources or {}, "raw": raw or {}, "source": source,
            "out_path": str(out_path), "result_path": str(result_path),
            **({"probe_rows": probe_rows} if probe_rows else {}),
            **({"options": options} if options else {}),
            **({"spark_conf": spark_conf} if spark_conf and engine == "spark" else {})}
    spec_path = workdir / f"{tag}.spec.json"
    spec_path.write_text(json.dumps(spec))

    started = time.perf_counter()
    src_root = str(Path(__file__).resolve().parents[1])
    # Polled, not waited on: a stop from the user kills the script at once, and the
    # timeout is enforced the same way.
    # Output goes to a file, not a pipe: a pipe nobody reads while polling fills up
    # and stalls the script.
    log_path = workdir / f"{tag}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen([sys.executable, "-m", "agent._child", str(spec_path)],
                                stdout=log, stderr=subprocess.STDOUT, text=True,
                                env={**_env(), "PYTHONPATH": src_root})
        stopped = None
        while proc.poll() is None:
            if should_stop and should_stop():
                stopped = "stopped by the user"
            elif time.perf_counter() - started > timeout_s:
                stopped = (f"timed out after {timeout_s:.0f}s - " + (
                    "the join is too large: keep only the columns and events needed "
                    "before joining" + (", or use the spark engine" if spark_available() else "")
                    if mode == "linkage" else
                    "one pass over the source: name only the columns you need, filter, then a "
                    "single groupby(key, period_end).agg(...) - no apply or loops"
                    if mode == "aggregate" else
                    "vectorise: no loops or apply over rows; aggregate with groupby, "
                    "filter before joining"))
            if stopped:
                proc.kill()
                proc.wait()
                return CodeResult(ok=False, mode=mode, error=stopped,
                                  elapsed_s=round(time.perf_counter() - started, 2))
            time.sleep(0.2)
    stdout, stderr = "", log_path.read_text(errors="replace")
    if not result_path.exists():
        elapsed = round(time.perf_counter() - started, 2)
        if proc.returncode in (-9, 137):
            # SIGKILL: the operating system ended it - the stderr tail (a pandas
            # warning, say) is not the reason and would point the agent the wrong way.
            return CodeResult(ok=False, mode=mode, elapsed_s=elapsed, error=(
                "the runner was killed by the operating system (exit -9) - almost always "
                "out of memory: the frames it loaded did not fit. Read less: in a probe, raw "
                "sources are already a sample; otherwise use only the columns you need, "
                "filter rows before joining, aggregate early, and never join two frames "
                "whose keys both repeat (many-to-many: the rows multiply)"
                + (" - or run on the spark engine." if spark_available() else ".")))
        return CodeResult(ok=False, mode=mode, elapsed_s=elapsed,
                          error=f"the runner died (exit {proc.returncode}): "
                                f"{(stderr or stdout)[-3000:]}")
    payload = json.loads(result_path.read_text())
    return CodeResult(ok=payload["ok"], mode=mode, stdout=payload.get("stdout", ""),
                      error=payload.get("error"), result=payload.get("result"),
                      feature=payload.get("feature"), elapsed_s=payload.get("elapsed_s", 0.0),
                      peak_mb=payload.get("peak_mb"), setup_s=payload.get("setup_s", 0.0),
                      out_path=str(out_path) if out_path.exists() else None)


def _env() -> dict[str, str]:
    import os

    return dict(os.environ)
