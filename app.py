# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "streamlit",
#     "polars==1.35.2",
#     "plotly>=5.0.0",
#     "diskcache==5.6.3",
# ]
# ///

import subprocess
import hashlib
import re
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
import polars as pl
import plotly.express as px

DOWNLOADS_DIR = Path(".downloads")
cache = None  # initialized lazily

TIMESTAMP_PATTERN = re.compile(r"\(.*?\s+(\d{10})\s+[+-]\d{4}\s+\d+\)")
VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.0$")

# ========================================
# Git helpers (unchanged from original)
# ========================================

def get_cache():
    global cache
    if cache is None:
        from diskcache import Cache
        cache = Cache("git-research", timeout=300)
    return cache


def run_git_command(cmd: list[str], repo_path: str) -> str:
    result = subprocess.run(cmd, cwd=repo_path, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"Git command failed: {result.stderr}")
    return result.stdout


def get_cached_repo_path(repo_url: str) -> Path:
    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    url_hash = hashlib.md5(repo_url.encode(), usedforsecurity=False).hexdigest()[:8]
    return DOWNLOADS_DIR / f"{repo_name}-{url_hash}"


def clone_or_update_repo(repo_url: str) -> Path:
    local_path = Path(repo_url).expanduser().resolve()
    if local_path.is_dir() and (local_path / ".git").exists():
        return local_path

    DOWNLOADS_DIR.mkdir(exist_ok=True)
    repo_path = get_cached_repo_path(repo_url)

    if repo_path.exists():
        subprocess.run(["git", "fetch", "--all"], cwd=repo_path, capture_output=True)
    else:
        subprocess.run(["git", "clone", repo_url, str(repo_path)], capture_output=True, check=True)
    return repo_path


def get_commit_list(repo_path: str) -> list[tuple[str, datetime]]:
    c = get_cache()
    cache_key = ("commits_v1", repo_path)
    cached = c.get(cache_key)
    if cached is not None:
        return cached
    output = run_git_command(["git", "log", "--format=%H %at", "--reverse"], repo_path)
    commits = []
    for line in output.strip().split("\n"):
        if line:
            parts = line.split()
            commits.append((parts[0], datetime.fromtimestamp(int(parts[1]))))
    c.set(cache_key, commits)
    return commits


def get_tracked_files(repo_path: str, commit_hash: str, extensions: list[str] | None = None) -> list[tuple[str, str]]:
    output = run_git_command(["git", "ls-tree", "-r", commit_hash], repo_path)
    results = []
    for line in output.strip().split("\n"):
        if not line:
            continue
        meta, file_path = line.split("\t", 1)
        blob_hash = meta.split()[2]
        if extensions and not any(file_path.endswith(ext) for ext in extensions):
            continue
        results.append((file_path, blob_hash))
    return results


def get_blame_info(repo_path: str, commit_hash: str, file_path: str) -> list[int]:
    try:
        output = run_git_command(["git", "blame", "-t", commit_hash, "--", file_path], repo_path)
    except (RuntimeError, UnicodeDecodeError):
        return []
    return [int(m.group(1)) for line in output.split("\n") if line and (m := TIMESTAMP_PATTERN.search(line))]


def get_blame_by_blob(blob_hash: str, repo_path: str, commit_hash: str, file_path: str) -> list[int]:
    c = get_cache()
    cache_key = ("blame_v1", blob_hash)
    cached = c.get(cache_key)
    if cached is not None:
        return cached
    result = get_blame_info(repo_path, commit_hash, file_path)
    c.set(cache_key, result)
    return result


_file_executor = ThreadPoolExecutor(max_workers=32)


def analyze_single_commit(repo_path: str, commit_hash: str, commit_timestamp: int, extensions: list[str] | None) -> list[tuple[int, int]]:
    files = get_tracked_files(repo_path, commit_hash, extensions)

    def blame_file(fb):
        file_path, blob_hash = fb
        return get_blame_by_blob(blob_hash, repo_path, commit_hash, file_path)

    results = []
    futures = {_file_executor.submit(blame_file, fb): fb for fb in files}
    for future in as_completed(futures):
        for ts in future.result():
            results.append((commit_timestamp, ts))
    return results


def sample_commits(commits, n_samples):
    if len(commits) <= n_samples:
        return commits
    step = len(commits) / n_samples
    indices = [int(i * step) for i in range(n_samples)]
    if indices[-1] != len(commits) - 1:
        indices[-1] = len(commits) - 1
    return [commits[i] for i in indices]


def parquet_dir_for_run(repo_path, sampled_commits, extensions):
    key = repr((repo_path, [(h, d.isoformat()) for h, d in sampled_commits], extensions))
    run_hash = hashlib.sha256(key.encode()).hexdigest()[:12]
    out = Path("git-research") / "parquet-chunks" / run_hash
    out.mkdir(parents=True, exist_ok=True)
    return out


def collect_blame_data(repo_path, sampled_commits, extensions, progress_bar):
    parquet_dir = parquet_dir_for_run(repo_path, sampled_commits, extensions)
    total = len(sampled_commits)
    done = 0

    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = {
            executor.submit(analyze_single_commit, str(repo_path), h, int(d.timestamp()), extensions): (h, d)
            for h, d in sampled_commits
        }
        for future in as_completed(futures):
            commit_hash, _ = futures[future]
            done += 1
            progress_bar.progress(done / total, text=f"[{done}/{total}] Analyzed {commit_hash[:8]}")
            out_path = parquet_dir / f"{commit_hash}.parquet"
            if not out_path.exists():
                rows = future.result()
                if rows:
                    commit_ts, line_ts = zip(*rows)
                    pl.DataFrame({
                        "commit_date": list(commit_ts),
                        "line_timestamp": list(line_ts),
                    }).write_parquet(out_path)

    return parquet_dir


def get_version_rows(repo_path, repo_name):
    version_rows = []
    result = subprocess.run(
        ["git", "for-each-ref", "--sort=creatordate", "--format=%(refname:short)|%(creatordate:unix)", "refs/tags"],
        cwd=repo_path, capture_output=True, text=True, encoding="utf-8",
    )
    for line in result.stdout.strip().split("\n"):
        if line and VERSION_RE.match(line.split("|")[0]):
            tag, ts = line.split("|", 1)
            if ts.strip():
                version_rows.append({"version": tag, "datetime": datetime.fromtimestamp(int(ts))})
    return version_rows


def derive_period(raw_df, granularity):
    ts_col = pl.from_epoch(pl.col("line_timestamp"), time_unit="s")

    if granularity == "Year":
        period_expr = ts_col.dt.year().cast(pl.Utf8).alias("period")
    elif granularity == "Day":
        period_expr = pl.concat_str(
            ts_col.dt.year().cast(pl.Utf8), pl.lit("-"),
            ts_col.dt.month().cast(pl.Utf8).str.pad_start(2, "0"), pl.lit("-"),
            ts_col.dt.day().cast(pl.Utf8).str.pad_start(2, "0"),
        ).alias("period")
    elif granularity == "Month":
        period_expr = pl.concat_str(
            ts_col.dt.year().cast(pl.Utf8), pl.lit("-"),
            ts_col.dt.month().cast(pl.Utf8).str.pad_start(2, "0"),
        ).alias("period")
    elif granularity == "Week":
        period_expr = pl.concat_str(
            ts_col.dt.year().cast(pl.Utf8), pl.lit("-W"),
            ts_col.dt.week().cast(pl.Utf8).str.pad_start(2, "0"),
        ).alias("period")
    else:  # Quarter
        period_expr = pl.concat_str(
            ts_col.dt.year().cast(pl.Utf8), pl.lit("-Q"),
            ((ts_col.dt.month() - 1) // 3 + 1).cast(pl.Utf8),
        ).alias("period")

    return (
        raw_df.with_columns(period_expr)
        .group_by(["commit_date", "period"])
        .len()
        .rename({"len": "line_count"})
        .sort(["commit_date", "period"])
    )


def build_chart(df, granularity, invert_layers, version_rows=None, show_versions=False):
    # Clip x-domain to trim sparse outlier commits on the left edge
    commit_totals = df.group_by("commit_date").agg(pl.col("line_count").sum()).sort("commit_date")
    max_lines = commit_totals["line_count"].max() if len(commit_totals) > 0 else 0
    threshold = max_lines * 0.01
    significant = commit_totals.filter(pl.col("line_count") > threshold)
    if len(significant) > 0:
        x_min = significant["commit_date"][0]
        df = df.filter(pl.col("commit_date") >= x_min)

    # Sort periods so stacking order is correct
    pdf = df.to_pandas()
    periods = sorted(pdf["period"].unique(), reverse=invert_layers)
    pdf["period"] = pdf["period"].astype("category")

    fig = px.area(
        pdf,
        x="commit_date",
        y="line_count",
        color="period",
        category_orders={"period": periods},
        color_discrete_sequence=px.colors.qualitative.D3,
        labels={"commit_date": "Date", "line_count": "Lines of Code", "period": f"{granularity} Added"},
        title="Code Archaeology: Lines of Code by Period Added",
    )

    if show_versions and version_rows:
        for row in version_rows:
            fig.add_vline(x=row["datetime"], line_dash="dash", line_color="gray", opacity=0.5,
                          annotation_text=row["version"], annotation_position="top")

    for trace in fig.data:
        # plotly area charts default to semi-transparent fills derived from line color
        # Set fillcolor explicitly to the line color for full opacity
        if trace.line and trace.line.color:
            trace.fillcolor = trace.line.color
            trace.line.width = 0
    fig.update_layout(height=600, hovermode="x unified", template="plotly_white")
    return fig


# ========================================
# Streamlit UI
# ========================================

st.set_page_config(page_title="Git Code Archaeology", layout="wide")
st.title("Git Code Archaeology")
st.caption("Visualize how code gets rewritten over time. "
           "Based on [gitcharts](https://github.com/koaning/gitcharts) by Vincent D. Warmerdam "
           "([video](https://www.youtube.com/watch?v=BxIsPxBAxHQ)).")

with st.sidebar:
    st.header("Configuration")
    repo_url = st.text_input("Repository (URL or local path)", value="")
    file_extensions = st.text_input("File extensions (comma-separated)", value=".py,.js,.ts,.svelte,.css,.java,.c,.cpp,.go,.rs")
    n_samples = st.slider("Commits to sample", 10, 300, 50, step=10)
    analyze_button = st.button("Analyze", type="primary")

    st.divider()
    st.header("Display")
    granularity = st.selectbox("Granularity", ["Day", "Week", "Month", "Quarter", "Year"], index=1)
    invert_layers = st.checkbox("Invert layers")
    show_versions = st.checkbox("Show version tags")

# Use session state to persist analysis results
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
    st.session_state.repo_name = None
    st.session_state.version_rows = []

if analyze_button and repo_url.strip():
    url = repo_url.strip()
    # Accept short GitHub references
    if "/" in url and not url.startswith(("http://", "https://", "git@", "/", ".")):
        url = f"https://github.com/{url}"

    with st.status("Analyzing repository...", expanded=True) as status:
        st.write("Cloning/updating repository...")
        repo_path = clone_or_update_repo(url)

        st.write("Getting commit history...")
        all_commits = get_commit_list(str(repo_path))
        sampled = sample_commits(all_commits, n_samples)
        st.write(f"Found **{len(all_commits)}** commits, sampling **{len(sampled)}**")

        extensions = [ext.strip() for ext in file_extensions.split(",") if ext.strip()] or None

        progress_bar = st.progress(0, text="Starting analysis...")
        parquet_dir = collect_blame_data(repo_path, sampled, extensions, progress_bar)

        parquet_files = list(parquet_dir.glob("*.parquet"))
        if parquet_files:
            raw_df = pl.read_parquet(parquet_files).with_columns(
                pl.from_epoch("commit_date", time_unit="s").alias("commit_date")
            )
        else:
            raw_df = pl.DataFrame({
                "commit_date": pl.Series([], dtype=pl.Datetime),
                "line_timestamp": pl.Series([], dtype=pl.Int64),
            })

        parts = url.rstrip("/").split("/")
        repo_name = parts[-1].replace(".git", "")

        st.session_state.raw_df = raw_df
        st.session_state.repo_name = repo_name
        st.session_state.version_rows = get_version_rows(str(repo_path), repo_name)
        status.update(label="Analysis complete!", state="complete")

# Render chart if data is available
if st.session_state.raw_df is not None and len(st.session_state.raw_df) > 0:
    df = derive_period(st.session_state.raw_df, granularity)
    fig = build_chart(df, granularity, invert_layers, st.session_state.version_rows, show_versions)
    st.plotly_chart(fig, use_container_width=True)
elif st.session_state.raw_df is not None:
    st.warning("No data found for the given configuration.")
else:
    st.info("Enter a repository URL or local path and click **Analyze** to get started.")
