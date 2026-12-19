"""
Batch and synchronous card artwork generator and deck CLI for Mind Your AI (`myai`).

Supports multi-deck workflows (`decks/<deck>/`) via the Gemini Batch API (`v1beta`):
  1. `decks`           - Lists available decks under `decks/` and their card/artwork counts.
  2. `submit`          - Inspects `decks/<deck>/local/raw-generations/` and active batch jobs,
                         then submits missing card illustrations as a Gemini Batch API job.
  3. `status`          - Checks tracked (or specified) batch jobs and automatically downloads,
                         validates, and saves finished PNGs to `local/raw-generations/`.
  4. `monitor`         - Polls active batch jobs with live progress bars until completion.
  5. `sync`            - Synchronous one-by-one generation with a progress bar.
  6. `build-prompts`   - Syncs `decks/<deck>/data/artwork-prompts.csv` against generated PNGs.
  7. `add-prompt`      - Appends a new prompt variant row for a card.
  8. `copy-candidates` - Copies candidate (or selected) PNGs into `decks/<deck>/artwork/`.
  9. `render-cards`    - Renders TGC upload assets, Print & Play PDFs, shop graphics, and QA proofs.
 10. `models`          - Lists image-generation models available on your Gemini API key.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import io
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from myai.build_prompts import (
    DECKS_DIR,
    add_prompt_to_csv,
    discover_decks,
    resolve_deck_paths,
    sync_and_rebuild_artwork_prompts,
)
from myai.citations import (
    load_bibtex,
    resolve_card_citation,
    resolve_full_citation,
    validate_deck_citations,
)
from myai.render_cards import export_site_deck, find_latest_cards_csv, render_deck

console = Console()

DEFAULT_ENV_FILE = Path(".env")
DEFAULT_BATCH_MODEL = "gemini-3.1-flash-image-preview"
DEFAULT_PRO_MODEL = "gemini-3-pro-image-preview"
DEFAULT_IMAGEN_MODEL = "imagen-3.0-generate-002"
DEFAULT_ASPECT_RATIO = "3:2"
DEFAULT_IMAGE_SIZE = "2K"

# Preferred fallback order when resolving image models against the live API
MODEL_FALLBACK_ALIASES: dict[str, list[str]] = {
    "gemini-nano-banana-2.1": [
        "gemini-nano-banana-2.1",
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-2.5-flash-image",
    ],
    "gemini-3.1-flash-image-preview": [
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
        "gemini-nano-banana-2.1",
        "gemini-3-pro-image-preview",
        "gemini-2.5-flash-image",
    ],
    "gemini-3-pro-image": [
        "gemini-3-pro-image",
        "gemini-3-pro-image-preview",
    ],
    "gemini-3-pro-image-preview": [
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
    ],
}

TERMINAL_JOB_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}

ACTIVE_JOB_STATES = {
    "JOB_STATE_UNSPECIFIED",
    "JOB_STATE_QUEUED",
    "JOB_STATE_PENDING",
    "JOB_STATE_RUNNING",
    "JOB_STATE_UPDATING",
}


@dataclass(frozen=True)
class ArtworkTask:
    """Represents a single card illustration to generate."""

    card_name: str
    variant: str  # "1", "2", "3", or "base"
    protagonist: str
    filename: str
    prompt: str


def load_api_key(env_path: Path = DEFAULT_ENV_FILE) -> str:
    """Load GEMINI_API_KEY from .env file or environment variables."""
    load_dotenv(dotenv_path=env_path)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise OSError(
            f"GEMINI_API_KEY not found in '{env_path}' or environment variables. "
            f"Add GEMINI_API_KEY=your_key to your .env file."
        )
    return api_key.strip()


def create_client(env_path: Path = DEFAULT_ENV_FILE) -> genai.Client:
    """
    Create a Google GenAI client pinned to `v1beta`.
    Note: google-genai >= 3.0 defaults to `v1` for the Interactions API, but
    Batch API (`batchGenerateContent`) and Files API require `v1beta`.
    """
    api_key = load_api_key(env_path)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def resolve_model_and_size(
    client: genai.Client,
    requested_model: str,
    requested_image_size: str | None,
) -> tuple[str, str | None]:
    """
    Check available models on the API key and resolve preview/GA aliases if needed.
    Also strips `image_size` if the resolved model is `gemini-2.5-flash-image`
    (which only supports 1K resolution and rejects `imageSize`).
    """
    clean_req = requested_model.removeprefix("models/")
    resolved_model = clean_req

    try:
        available: set[str] = set()
        for m in client.models.list():
            if m.name:
                available.add(m.name.removeprefix("models/"))
        if available and clean_req not in available:
            candidates = MODEL_FALLBACK_ALIASES.get(clean_req, [])
            for cand in candidates:
                if cand in available:
                    console.print(
                        f"[yellow]Note: Model '{clean_req}' not found on this endpoint; "
                        f"using available model '[bold]{cand}[/bold]' instead.[/yellow]"
                    )
                    resolved_model = cand
                    break
            else:
                img_models = sorted(m for m in available if "image" in m or "banana" in m)
                console.print(
                    f"[yellow]Warning: Model '{clean_req}' was not listed in client.models.list(). "
                    f"Available image models: {', '.join(img_models) or 'none found'}[/yellow]"
                )
    except Exception:
        pass

    image_size = requested_image_size
    if "2.5-flash-image" in resolved_model and image_size is not None:
        console.print(
            f"[yellow]Note: '{resolved_model}' only supports standard 1K output; "
            f"omitting --image-size={image_size}.[/yellow]"
        )
        image_size = None

    return resolved_model, image_size


def wait_for_file_active(client: genai.Client, file_obj: types.File, timeout_s: float = 30.0) -> types.File:
    """Wait until an uploaded Gemini File transitions from PROCESSING to ACTIVE."""
    if not file_obj.name:
        return file_obj
    start = time.monotonic()
    current = file_obj
    while True:
        state_name = (
            current.state.name
            if current.state and hasattr(current.state, "name")
            else str(current.state or "")
        )
        if state_name in {"ACTIVE", "STATE_UNSPECIFIED", ""}:
            return current
        if state_name == "FAILED":
            raise RuntimeError(f"Uploaded file {file_obj.name} failed processing on server.")
        if time.monotonic() - start > timeout_s:
            return current
        time.sleep(1.0)
        current = client.files.get(name=file_obj.name)


def state_file_path(out_dir: Path) -> Path:
    return out_dir / ".batch_state.json"


def batch_work_dir(out_dir: Path) -> Path:
    path = out_dir / ".batches"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_batch_state(out_dir: Path) -> dict[str, Any]:
    path = state_file_path(out_dir)
    if not path.exists():
        return {"jobs": {}}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "jobs" in data:
                return data
    except Exception as exc:
        console.print(f"[yellow]Warning: Could not read {path}: {exc}[/yellow]")
    return {"jobs": {}}


def save_batch_state(out_dir: Path, state: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = state_file_path(out_dir)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    tmp_path.replace(path)


def is_valid_existing_image(path: Path) -> bool:
    """Return True if path exists and is a non-empty, readable PNG file."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def save_png_atomically(img_bytes: bytes, out_path: Path) -> tuple[int, int]:
    """Validate image bytes with Pillow and write atomically to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(io.BytesIO(img_bytes))
    width, height = img.size
    tmp_path = out_path.with_suffix(".png.tmp")
    img.save(tmp_path, format="PNG")
    tmp_path.replace(out_path)
    return width, height


def load_tasks_from_csv(
    csv_path: Path,
    only_cards: list[str] | None = None,
    variants: list[int] | None = None,
) -> list[ArtworkTask]:
    """Load target card artwork tasks from `decks/<deck>/data/artwork-prompts.csv`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"card", "version", "prompt"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"{csv_path} is missing required columns: {missing}")

    if only_cards:
        df = df[df["card"].isin(only_cards)]
    if variants is not None:
        str_vars = {str(v) for v in variants}
        df = df[df["version"].astype(str).isin(str_vars)]

    tasks: list[ArtworkTask] = []
    for _, row in df.iterrows():
        card_name = str(row["card"]).strip()
        version_str = str(row["version"]).strip()
        if not card_name or not version_str or pd.isna(row.get("prompt")):
            continue
        art_file = (
            str(row["art_file"]).strip()
            if "art_file" in df.columns and pd.notna(row.get("art_file")) and str(row["art_file"]).strip()
            else f"{card_name}-v{version_str}.png"
        )
        prot = str(row.get("protagonist", "") or "").strip() if pd.notna(row.get("protagonist")) else ""
        tasks.append(
            ArtworkTask(
                card_name=card_name,
                variant=version_str,
                protagonist=prot,
                filename=art_file,
                prompt=str(row["prompt"]).strip(),
            )
        )
    return tasks


def fetch_raw_batch_info(client: genai.Client, job_name: str) -> tuple[types.BatchJob, dict[str, Any]]:
    """
    Fetch both the SDK BatchJob and the raw REST dictionary so we can read
    `metadata.batchStats` (requestCount, successfulRequestCount, pendingRequestCount,
    failedRequestCount) which the Gemini Developer API returns while running.
    """
    normalized_name = job_name if job_name.startswith("batches/") else f"batches/{job_name}"
    batch_job = client.batches.get(name=normalized_name)

    raw_stats: dict[str, Any] = {}
    try:
        raw_resp = client._api_client.request("get", normalized_name, {})
        if raw_resp and raw_resp.body:
            raw_dict = json.loads(raw_resp.body)
            metadata = raw_dict.get("metadata", {})
            raw_stats = metadata.get("batchStats", {}) or {}
    except Exception:
        pass

    return batch_job, raw_stats


def get_job_state_str(batch_job: types.BatchJob) -> str:
    if batch_job.state is None:
        return "JOB_STATE_UNSPECIFIED"
    return batch_job.state.name if hasattr(batch_job.state, "name") else str(batch_job.state)


def extract_image_bytes_from_parts(parts: list[Any]) -> bytes | None:
    for part in parts:
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None and getattr(inline_data, "data", None):
            data = inline_data.data
            if isinstance(data, str):
                return base64.b64decode(data)
            return bytes(data)
        if isinstance(part, dict):
            inline_dict = part.get("inlineData") or part.get("inline_data")
            if inline_dict and inline_dict.get("data"):
                raw = inline_dict["data"]
                return base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
    return None


def download_and_save_batch_results(
    client: genai.Client,
    batch_job: types.BatchJob,
    job_record: dict[str, Any],
    out_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Download and save all generated images from a finished BatchJob.
    Supports both file-based outputs (`batch_job.dest.file_name`) and
    inlined outputs (`batch_job.dest.inlined_responses`).
    """
    dest = batch_job.dest
    if dest is None:
        console.print(f"[yellow]Batch job {batch_job.name} has no output destination (`dest`).[/yellow]")
        return {"saved": 0, "skipped": 0, "failed": 0, "errors": {}}

    expected_files: list[str] = job_record.get("files", [])
    total_expected = len(expected_files) if expected_files else None

    saved = 0
    skipped = 0
    failed = 0
    errors: dict[str, str] = {}

    if dest.file_name:
        local_jsonl = batch_work_dir(out_dir) / f"{batch_job.name.replace('/', '_')}_results.jsonl"
        console.print(
            f"[cyan]Downloading batch result file [bold]{dest.file_name}[/bold] -> {local_jsonl}...[/cyan]"
        )
        client.files.download(file=dest.file_name, destination=local_jsonl)

        with local_jsonl.open("r", encoding="utf-8") as f:
            total_lines = sum(1 for line in f if line.strip())

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            ptask = progress.add_task(
                "Extracting & validating PNGs", total=total_lines or total_expected or 1
            )
            with local_jsonl.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    filename = (
                        record.get("key")
                        or (record.get("metadata") or {}).get("key")
                        or (expected_files[idx] if idx < len(expected_files) else f"unknown_{idx}.png")
                    )
                    out_path = out_dir / filename

                    if not overwrite and is_valid_existing_image(out_path):
                        skipped += 1
                        progress.advance(ptask)
                        continue

                    if "error" in record and record["error"]:
                        failed += 1
                        err_msg = record["error"].get("message") or str(record["error"])
                        errors[filename] = err_msg
                        console.print(f"  [red][ERROR][/red] {filename}: {err_msg}")
                        progress.advance(ptask)
                        continue

                    resp_obj = record.get("response") or {}
                    candidates = resp_obj.get("candidates") or []
                    img_bytes: bytes | None = None
                    if candidates:
                        content = candidates[0].get("content") or {}
                        parts = content.get("parts") or []
                        img_bytes = extract_image_bytes_from_parts(parts)

                    if img_bytes:
                        width, height = save_png_atomically(img_bytes, out_path)
                        saved += 1
                        console.print(f"  [green][SAVED][/green] {out_path.name} ({width}x{height})")
                    else:
                        failed += 1
                        finish_reason = (
                            candidates[0].get("finishReason", "UNKNOWN") if candidates else "NO_CANDIDATES"
                        )
                        prompt_feedback = resp_obj.get("promptFeedback")
                        err_detail = (
                            f"No image in response (finishReason={finish_reason}, feedback={prompt_feedback})"
                        )
                        errors[filename] = err_detail
                        console.print(f"  [red][FAIL ][/red] {filename}: {err_detail}")

                    progress.advance(ptask)

    elif dest.inlined_responses:
        responses = dest.inlined_responses
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            ptask = progress.add_task("Extracting & validating inline PNGs", total=len(responses))
            for idx, inlined_resp in enumerate(responses):
                meta = inlined_resp.metadata or {}
                filename = meta.get("key") or (
                    expected_files[idx] if idx < len(expected_files) else f"unknown_{idx}.png"
                )
                out_path = out_dir / filename

                if not overwrite and is_valid_existing_image(out_path):
                    skipped += 1
                    progress.advance(ptask)
                    continue

                if inlined_resp.error:
                    failed += 1
                    err_msg = inlined_resp.error.message or str(inlined_resp.error)
                    errors[filename] = err_msg
                    console.print(f"  [red][ERROR][/red] {filename}: {err_msg}")
                    progress.advance(ptask)
                    continue

                img_bytes = None
                if (
                    inlined_resp.response
                    and inlined_resp.response.candidates
                    and inlined_resp.response.candidates[0].content
                    and inlined_resp.response.candidates[0].content.parts
                ):
                    img_bytes = extract_image_bytes_from_parts(
                        inlined_resp.response.candidates[0].content.parts
                    )

                if img_bytes:
                    width, height = save_png_atomically(img_bytes, out_path)
                    saved += 1
                    console.print(f"  [green][SAVED][/green] {out_path.name} ({width}x{height})")
                else:
                    failed += 1
                    err_detail = "No image bytes found in inlined response."
                    errors[filename] = err_detail
                    console.print(f"  [red][FAIL ][/red] {filename}: {err_detail}")

                progress.advance(ptask)

    return {"saved": saved, "skipped": skipped, "failed": failed, "errors": errors}


def refresh_tracked_jobs(
    client: genai.Client,
    out_dir: Path,
    auto_download: bool = True,
    target_job_id: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Refresh status of tracked batch jobs in `.batch_state.json` (or a specific `--job-id`).
    Downloads results for newly completed jobs if `auto_download=True`.
    """
    state = load_batch_state(out_dir)
    jobs: dict[str, Any] = state.setdefault("jobs", {})

    if target_job_id:
        norm_id = target_job_id if target_job_id.startswith("batches/") else f"batches/{target_job_id}"
        if norm_id not in jobs:
            jobs[norm_id] = {
                "job_name": norm_id,
                "submitted_at": None,
                "model": "unknown",
                "submission_mode": "unknown",
                "files": [],
                "downloaded": False,
            }
        job_keys = [norm_id]
    else:
        job_keys = list(jobs.keys())

    if not job_keys:
        console.print(f"[yellow]No tracked batch jobs found in {out_dir}/.batch_state.json.[/yellow]")
        return state

    table = Table(title="Gemini Batch Jobs Status", show_lines=True)
    table.add_column("Job Name", style="cyan", no_wrap=True)
    table.add_column("Model", style="magenta")
    table.add_column("State", style="bold")
    table.add_column("Batch Progress", justify="right")
    table.add_column("Downloaded", justify="center")
    table.add_column("Submitted At")

    for job_name in job_keys:
        record = jobs[job_name]
        try:
            batch_job, raw_stats = fetch_raw_batch_info(client, job_name)
        except Exception as exc:
            console.print(f"[red]Failed to query {job_name}: {exc}[/red]")
            continue

        state_str = get_job_state_str(batch_job)
        record["state"] = state_str
        record["updated_at"] = dt.datetime.now(dt.UTC).isoformat()
        if batch_job.model:
            record["model"] = batch_job.model

        req_count = int(raw_stats.get("requestCount", len(record.get("files", []))) or 0)
        succ_count = int(raw_stats.get("successfulRequestCount", 0) or 0)
        fail_count = int(raw_stats.get("failedRequestCount", 0) or 0)
        pend_count = int(raw_stats.get("pendingRequestCount", 0) or 0)
        record["batch_stats"] = {
            "request_count": req_count,
            "successful_count": succ_count,
            "failed_count": fail_count,
            "pending_count": pend_count,
        }

        if (
            state_str in {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
            and auto_download
            and (not record.get("downloaded") or overwrite)
        ):
            console.print(
                f"\n[bold green]Job {job_name} finished ({state_str})! Downloading results...[/bold green]"
            )
            dl_summary = download_and_save_batch_results(
                client=client,
                batch_job=batch_job,
                job_record=record,
                out_dir=out_dir,
                overwrite=overwrite,
            )
            record["downloaded"] = True
            record["download_summary"] = dl_summary
            save_batch_state(out_dir, state)

        if req_count > 0 and (succ_count or fail_count or pend_count):
            progress_str = f"{succ_count}/{req_count} ok"
            if fail_count:
                progress_str += f" ({fail_count} err)"
        elif state_str == "JOB_STATE_SUCCEEDED":
            progress_str = f"{req_count}/{req_count} ok" if req_count else "100%"
        else:
            progress_str = f"0/{req_count} (queued/running)" if req_count else "-"

        state_color = {
            "JOB_STATE_SUCCEEDED": "green",
            "JOB_STATE_PARTIALLY_SUCCEEDED": "yellow",
            "JOB_STATE_RUNNING": "blue",
            "JOB_STATE_PENDING": "cyan",
            "JOB_STATE_QUEUED": "cyan",
            "JOB_STATE_FAILED": "red",
            "JOB_STATE_CANCELLED": "red",
            "JOB_STATE_EXPIRED": "red",
        }.get(state_str, "white")

        table.add_row(
            job_name,
            str(record.get("model", "")),
            f"[{state_color}]{state_str}[/{state_color}]",
            progress_str,
            "Yes" if record.get("downloaded") else "No",
            str(record.get("submitted_at") or "-"),
        )

    save_batch_state(out_dir, state)
    console.print(table)
    return state


def build_generation_config_dict(aspect_ratio: str, image_size: str | None) -> dict[str, Any]:
    """Build generation_config dict for JSONL batch requests."""
    image_cfg: dict[str, Any] = {"aspectRatio": aspect_ratio}
    if image_size:
        image_cfg["imageSize"] = image_size
    return {
        "responseModalities": ["TEXT", "IMAGE"],
        "imageConfig": image_cfg,
    }


def build_sdk_generation_config(aspect_ratio: str, image_size: str | None) -> types.GenerateContentConfig:
    """Build google.genai GenerateContentConfig for inline batch or sync requests."""
    image_cfg_kwargs: dict[str, Any] = {"aspect_ratio": aspect_ratio}
    if image_size:
        image_cfg_kwargs["image_size"] = image_size
    return types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        image_config=types.ImageConfig(**image_cfg_kwargs),
    )


def submit_inline_batch(
    client: genai.Client,
    model: str,
    chunk: list[ArtworkTask],
    display_name: str,
    aspect_ratio: str,
    image_size: str | None,
) -> types.BatchJob:
    sdk_cfg = build_sdk_generation_config(aspect_ratio, image_size)
    inlined_reqs = [
        types.InlinedRequest(
            contents=[item.prompt],
            metadata={
                "key": item.filename,
                "card": item.card_name,
                "variant": item.variant,
            },
            config=sdk_cfg,
        )
        for item in chunk
    ]
    console.print(
        f"[cyan]Submitting inline batch job ({len(chunk)} request(s)) using model '[bold]{model}[/bold]'...[/cyan]"
    )
    return client.batches.create(
        model=model,
        src=inlined_reqs,
        config=types.CreateBatchJobConfig(display_name=display_name),
    )


def cmd_submit(args: argparse.Namespace) -> None:
    """Submit missing card artwork tasks to the Gemini Batch API."""
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if csv_path.name == "artwork-prompts.csv" and csv_path.exists():
        sync_and_rebuild_artwork_prompts(prompts_csv=csv_path, out_dir=out_dir)

    tasks = load_tasks_from_csv(
        csv_path=csv_path,
        only_cards=args.only_cards,
        variants=args.variants,
    )
    if not tasks:
        console.print("[yellow]No matching tasks found in CSV.[/yellow]")
        return

    state = load_batch_state(out_dir)
    client: genai.Client | None = None

    if not args.dry_run:
        client = create_client(Path(args.env_file))
        active_prior_jobs = [
            jname
            for jname, jrec in state.get("jobs", {}).items()
            if jrec.get("state") in ACTIVE_JOB_STATES
            or (jrec.get("state") == "JOB_STATE_SUCCEEDED" and not jrec.get("downloaded"))
        ]
        if active_prior_jobs and not args.no_refresh:
            console.print(
                f"[cyan]Checking {len(active_prior_jobs)} existing tracked batch job(s) before submitting...[/cyan]"
            )
            state = refresh_tracked_jobs(client=client, out_dir=out_dir, auto_download=True)

    in_flight_files: dict[str, str] = {}
    for jname, jrec in state.get("jobs", {}).items():
        if jrec.get("state") in ACTIVE_JOB_STATES:
            for fname in jrec.get("files", []):
                in_flight_files[fname] = jname

    to_submit: list[ArtworkTask] = []
    skipped_on_disk: list[str] = []
    skipped_in_flight: list[tuple[str, str]] = []

    for task in tasks:
        out_path = out_dir / task.filename
        if not args.force and is_valid_existing_image(out_path):
            skipped_on_disk.append(task.filename)
            continue
        if not args.force and task.filename in in_flight_files:
            skipped_in_flight.append((task.filename, in_flight_files[task.filename]))
            continue
        to_submit.append(task)

    summary = Table(title="Pre-Submission Artwork Audit", show_header=True)
    summary.add_column("Category", style="bold")
    summary.add_column("Count", justify="right")
    summary.add_row("Total target images in CSV selection", str(len(tasks)))
    summary.add_row(f"[green]Already completed in {out_dir}/ (skipped)[/green]", str(len(skipped_on_disk)))
    summary.add_row(
        "[cyan]Already in-flight in active batch job (skipped)[/cyan]", str(len(skipped_in_flight))
    )
    summary.add_row("[bold yellow]New images to submit[/bold yellow]", str(len(to_submit)))
    console.print(summary)

    if not to_submit:
        console.print(
            "[bold green]All requested card artwork is already generated or in flight![/bold green]"
        )
        return

    if args.dry_run:
        console.print("[yellow]Dry-run mode enabled; skipping API submission.[/yellow]")
        for t in to_submit[:15]:
            console.print(f"  Would submit: {t.filename} ({t.card_name} v{t.variant})")
        if len(to_submit) > 15:
            console.print(f"  ... and {len(to_submit) - 15} more.")
        return

    assert client is not None
    req_model = args.model or DEFAULT_BATCH_MODEL
    if req_model.startswith("imagen"):
        raise ValueError(
            f"Model '{req_model}' is an Imagen model. The Gemini Developer Batch API (`batches.create` / "
            f"`batchGenerateContent`) only supports Gemini native image models. "
            f"Use `sync --backend imagen` if you want to call the synchronous Imagen API."
        )

    model, image_size = resolve_model_and_size(client, req_model, args.image_size)

    chunk_size = args.chunk_size or (len(to_submit) if args.submission_mode == "file" else 20)
    chunks = [to_submit[i : i + chunk_size] for i in range(0, len(to_submit), chunk_size)]

    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")

    deck_label = Path(args.deck).name.replace("-", "_")
    for chunk_idx, chunk in enumerate(chunks, start=1):
        suffix = f"_part{chunk_idx}" if len(chunks) > 1 else ""
        display_name = f"myai_{deck_label}_{timestamp}{suffix}"
        uploaded_file_name: str | None = None
        actual_mode = args.submission_mode

        if actual_mode == "file":
            jsonl_path = batch_work_dir(out_dir) / f"{display_name}_input.jsonl"
            gen_cfg_dict = build_generation_config_dict(args.aspect_ratio, image_size)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                ptask = progress.add_task(f"Writing batch JSONL ({jsonl_path.name})", total=len(chunk))
                with jsonl_path.open("w", encoding="utf-8") as f:
                    for item in chunk:
                        line_obj = {
                            "key": item.filename,
                            "request": {
                                "contents": [
                                    {
                                        "parts": [{"text": item.prompt}],
                                    }
                                ],
                                "generation_config": gen_cfg_dict,
                            },
                        }
                        f.write(json.dumps(line_obj, ensure_ascii=False) + "\n")
                        progress.advance(ptask)

            console.print(
                f"[cyan]Uploading {jsonl_path.name} ({len(chunk)} request(s)) to Gemini Files API (v1beta)...[/cyan]"
            )
            uploaded_file = client.files.upload(
                file=jsonl_path,
                config=types.UploadFileConfig(
                    mime_type="jsonl",
                    display_name=display_name,
                ),
            )
            uploaded_file = wait_for_file_active(client, uploaded_file)
            console.print(
                f"[cyan]Submitting batch job for {uploaded_file.name} using model '[bold]{model}[/bold]'...[/cyan]"
            )
            try:
                batch_job = client.batches.create(
                    model=model,
                    src=uploaded_file.name,
                    config=types.CreateBatchJobConfig(display_name=display_name),
                )
                uploaded_file_name = uploaded_file.name
            except Exception as exc:
                if "FAILED_PRECONDITION" in str(exc) and len(chunk) <= 25:
                    console.print(
                        f"[yellow]File-based batch returned FAILED_PRECONDITION ({exc}); "
                        f"retrying with inline batch submission for {len(chunk)} request(s)...[/yellow]"
                    )
                    batch_job = submit_inline_batch(
                        client=client,
                        model=model,
                        chunk=chunk,
                        display_name=display_name,
                        aspect_ratio=args.aspect_ratio,
                        image_size=image_size,
                    )
                    actual_mode = "inline"
                else:
                    raise
        else:
            batch_job = submit_inline_batch(
                client=client,
                model=model,
                chunk=chunk,
                display_name=display_name,
                aspect_ratio=args.aspect_ratio,
                image_size=image_size,
            )

        job_state_str = get_job_state_str(batch_job)
        state.setdefault("jobs", {})[batch_job.name] = {
            "job_name": batch_job.name,
            "display_name": display_name,
            "model": model,
            "aspect_ratio": args.aspect_ratio,
            "image_size": image_size,
            "submission_mode": actual_mode,
            "uploaded_file": uploaded_file_name,
            "submitted_at": dt.datetime.now(dt.UTC).isoformat(),
            "state": job_state_str,
            "downloaded": False,
            "files": [item.filename for item in chunk],
        }
        save_batch_state(out_dir, state)

        console.print(
            Panel.fit(
                f"[bold green]Submitted Batch Job:[/bold green] [cyan]{batch_job.name}[/cyan]\n"
                f"[bold]Display Name:[/bold] {display_name}\n"
                f"[bold]Model:[/bold] {model}\n"
                f"[bold]Resolution:[/bold] {image_size or '1K (default)'} ({args.aspect_ratio})\n"
                f"[bold]Submission Mode:[/bold] {actual_mode}\n"
                f"[bold]Images in Batch:[/bold] {len(chunk)}\n"
                f"[bold]Initial State:[/bold] {job_state_str}\n\n"
                f"Run [bold]mise run status[/bold] to check once or [bold]mise run monitor[/bold] to watch live.",
                title="Batch Job Created",
            )
        )


def cmd_status(args: argparse.Namespace) -> None:
    """Check status of batch jobs and download any completed artwork."""
    out_dir = Path(args.out_dir)
    client = create_client(Path(args.env_file))

    refresh_tracked_jobs(
        client=client,
        out_dir=out_dir,
        auto_download=not args.no_download,
        target_job_id=args.job_id,
        overwrite=args.overwrite,
    )

    csv_path = Path(args.csv)
    if csv_path.exists():
        if csv_path.name == "artwork-prompts.csv":
            sync_and_rebuild_artwork_prompts(prompts_csv=csv_path, out_dir=out_dir)
        tasks = load_tasks_from_csv(
            csv_path=csv_path,
            only_cards=args.only_cards,
            variants=args.variants,
        )
        done_count = sum(1 for t in tasks if is_valid_existing_image(out_dir / t.filename))
        console.print(
            f"\n[bold]Overall Output Directory Progress:[/bold] "
            f"[green]{done_count}[/green] / {len(tasks)} target PNGs present in [cyan]{out_dir}/[/cyan]"
        )


def cmd_monitor(args: argparse.Namespace) -> None:
    """Poll active batch jobs with live progress bars until completion, then download results."""
    out_dir = Path(args.out_dir)
    csv_path = Path(args.csv)
    client = create_client(Path(args.env_file))

    state = load_batch_state(out_dir)
    jobs = state.get("jobs", {})

    if args.job_id:
        norm_id = args.job_id if args.job_id.startswith("batches/") else f"batches/{args.job_id}"
        if norm_id not in jobs:
            jobs[norm_id] = {
                "job_name": norm_id,
                "model": "unknown",
                "files": [],
                "downloaded": False,
                "state": "JOB_STATE_RUNNING",
            }
        active_job_names = [norm_id]
    else:
        active_job_names = [
            jname
            for jname, jrec in jobs.items()
            if jrec.get("state") not in TERMINAL_JOB_STATES or not jrec.get("downloaded")
        ]

    if not active_job_names:
        console.print("[green]No active or undownloaded batch jobs to monitor.[/green]")
        cmd_status(args)
        return

    console.print(
        f"[cyan]Monitoring {len(active_job_names)} batch job(s) "
        f"(polling every {args.poll_interval:.0f}s; Ctrl+C to stop watching—job continues on server)...[/cyan]"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.fields[status_text]}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_bars: dict[str, Any] = {}
        for jname in active_job_names:
            jrec = jobs.get(jname, {})
            total_reqs = max(len(jrec.get("files", [])), 1)
            short_name = jname.split("/")[-1][:16]
            task_bars[jname] = progress.add_task(
                f"Batch {short_name}",
                total=total_reqs,
                completed=0,
                status_text=jrec.get("state", "CHECKING"),
            )

        while True:
            still_running = False
            for jname in active_job_names:
                jrec = jobs[jname]
                batch_job, raw_stats = fetch_raw_batch_info(client, jname)
                state_str = get_job_state_str(batch_job)
                jrec["state"] = state_str
                jrec["updated_at"] = dt.datetime.now(dt.UTC).isoformat()

                req_count = int(raw_stats.get("requestCount", len(jrec.get("files", []))) or 1)
                succ_count = int(raw_stats.get("successfulRequestCount", 0) or 0)
                fail_count = int(raw_stats.get("failedRequestCount", 0) or 0)
                completed_reqs = succ_count + fail_count

                if state_str == "JOB_STATE_SUCCEEDED" and completed_reqs == 0:
                    completed_reqs = req_count

                progress.update(
                    task_bars[jname],
                    total=req_count,
                    completed=completed_reqs,
                    status_text=f"{state_str} (ok={succ_count}, fail={fail_count})",
                )

                if state_str not in TERMINAL_JOB_STATES:
                    still_running = True

            save_batch_state(out_dir, state)
            if not still_running:
                break
            time.sleep(args.poll_interval)

    refresh_tracked_jobs(
        client=client,
        out_dir=out_dir,
        auto_download=True,
        target_job_id=args.job_id,
        overwrite=args.overwrite,
    )

    if csv_path.exists():
        if csv_path.name == "artwork-prompts.csv":
            sync_and_rebuild_artwork_prompts(prompts_csv=csv_path, out_dir=out_dir)
        all_tasks = load_tasks_from_csv(csv_path=csv_path)
        done_count = sum(1 for t in all_tasks if is_valid_existing_image(out_dir / t.filename))
        console.print(
            f"\n[bold green]Done![/bold green] {done_count}/{len(all_tasks)} artwork files present in [cyan]{out_dir}/[/cyan]."
        )


def generate_with_imagen(client: genai.Client, prompt: str, model: str, aspect_ratio: str) -> bytes:
    """Generate an image synchronously using Imagen (`models.generate_images`)."""
    result = client.models.generate_images(
        model=model,
        prompt=prompt,
        config=types.GenerateImagesConfig(
            number_of_images=1,
            output_mime_type="image/png",
            aspect_ratio=aspect_ratio,
            person_generation="ALLOW_ADULT",
        ),
    )
    if not result.generated_images:
        raise RuntimeError("No image returned by Imagen API.")
    return result.generated_images[0].image.image_bytes


def generate_with_gemini_native(
    client: genai.Client,
    prompt: str,
    model: str,
    aspect_ratio: str,
    image_size: str | None = None,
) -> bytes:
    """Generate an image synchronously using Gemini native image generation."""
    response = client.models.generate_content(
        model=model,
        contents=[prompt],
        config=build_sdk_generation_config(aspect_ratio=aspect_ratio, image_size=image_size),
    )
    if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
        img_bytes = extract_image_bytes_from_parts(response.candidates[0].content.parts)
        if img_bytes:
            return img_bytes
    raise RuntimeError("No image bytes found in Gemini response.")


def cmd_sync(args: argparse.Namespace) -> None:
    """Synchronous one-by-one generation with progress bar and exponential backoff."""
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = create_client(Path(args.env_file))

    req_model = args.model or (DEFAULT_IMAGEN_MODEL if args.backend == "imagen" else DEFAULT_BATCH_MODEL)
    if args.backend == "gemini":
        model, image_size = resolve_model_and_size(client, req_model, args.image_size)
    else:
        model, image_size = req_model, None

    tasks = load_tasks_from_csv(
        csv_path=csv_path,
        only_cards=args.only_cards,
        variants=args.variants,
    )
    pending = [t for t in tasks if args.force or not is_valid_existing_image(out_dir / t.filename)]
    skipped = len(tasks) - len(pending)

    console.print(
        f"Loaded {len(tasks)} target images ({skipped} already exist in {out_dir}/, "
        f"{len(pending)} to generate synchronously with '[bold]{model}[/bold]')."
    )
    if not pending:
        return

    completed = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        ptask = progress.add_task("Generating card artwork", total=len(pending))
        for item in pending:
            progress.update(ptask, description=f"Generating {item.filename}")
            out_path = out_dir / item.filename

            for attempt in range(1, args.max_retries + 1):
                try:
                    if args.backend == "imagen":
                        img_bytes = generate_with_imagen(client, item.prompt, model, args.aspect_ratio)
                    else:
                        img_bytes = generate_with_gemini_native(
                            client, item.prompt, model, args.aspect_ratio, image_size
                        )
                    width, height = save_png_atomically(img_bytes, out_path)
                    completed += 1
                    console.print(f"  [green][DONE][/green] {out_path.name} ({width}x{height})")
                    break
                except Exception as exc:
                    if attempt == args.max_retries:
                        console.print(f"  [red][FAIL][/red] {item.filename}: {exc}")
                        raise
                    sleep_s = 4.0 * (2 ** (attempt - 1))
                    console.print(
                        f"  [yellow][Attempt {attempt}/{args.max_retries} failed: {exc}] "
                        f"Retrying in {sleep_s:.1f}s...[/yellow]"
                    )
                    time.sleep(sleep_s)

            progress.advance(ptask)
            if completed < len(pending):
                time.sleep(args.delay)

    console.print(
        f"\n[bold green]Finished![/bold green] Generated: {completed}, Skipped: {skipped}, "
        f"Output folder: {out_dir.resolve()}"
    )


def cmd_models(args: argparse.Namespace) -> None:
    """List image-generation models available on the configured Gemini API key."""
    client = create_client(Path(args.env_file))
    table = Table(title="Available Image Models on Your Gemini API Key (v1beta)", show_lines=True)
    table.add_column("Model ID", style="cyan", no_wrap=True)
    table.add_column("Display Name", style="bold")
    table.add_column("Supported Actions", style="green")

    for m in client.models.list():
        name = (m.name or "").removeprefix("models/")
        actions = list(getattr(m, "supported_actions", None) or [])
        if "image" in name or "imagen" in name or "banana" in name:
            table.add_row(
                name,
                str(getattr(m, "display_name", "") or "-"),
                ", ".join(actions) if actions else "-",
            )
    console.print(table)


def cmd_decks(args: argparse.Namespace) -> None:
    """List available Mind Your AI decks under `decks/` with card and artwork counts."""
    decks_root = Path(args.decks_dir)
    if not decks_root.exists():
        console.print(f"[yellow]No decks directory found at {decks_root}/.[/yellow]")
        return

    deck_dirs = sorted(p for p in decks_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not deck_dirs:
        console.print(f"[yellow]No decks found under {decks_root}/.[/yellow]")
        return

    table = Table(title="Mind Your AI Decks", show_lines=True)
    table.add_column("Deck", style="cyan bold", no_wrap=True)
    table.add_column("Cards CSV", style="green")
    table.add_column("Prompt Rows", justify="right")
    table.add_column("Raw Output PNGs", justify="right")
    table.add_column("Curated Artwork", justify="right")

    for d in deck_dirs:
        paths = resolve_deck_paths(str(d))
        card_csvs = (
            sorted(p.name for p in paths.data_dir.glob("*.csv") if p.name != "artwork-prompts.csv")
            if paths.data_dir.exists()
            else []
        )
        prompt_count = "-"
        if paths.prompts_csv.exists():
            try:
                prompt_count = str(len(pd.read_csv(paths.prompts_csv)))
            except Exception:
                prompt_count = "err"
        output_count = str(len(list(paths.output_dir.glob("*.png")))) if paths.output_dir.exists() else "0"
        artwork_count = (
            str(len([p for p in paths.artwork_dir.glob("*.png") if p.name != "emblem.png"]))
            if paths.artwork_dir.exists()
            else "0"
        )
        env_deck = os.environ.get("MYAI_DECK")
        marker = " ($MYAI_DECK)" if env_deck and d.name == env_deck else ""
        table.add_row(
            f"{d.name}{marker}",
            ", ".join(card_csvs) if card_csvs else "-",
            prompt_count,
            output_count,
            artwork_count,
        )

    console.print(table)


def cmd_build_prompts(args: argparse.Namespace) -> None:
    """Sync and rebuild `decks/<deck>/data/artwork-prompts.csv`."""
    prompts_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    total_rows, gen_count = sync_and_rebuild_artwork_prompts(
        prompts_csv=prompts_path,
        out_dir=out_dir,
        rebuild_all_prompts=args.rebuild_all,
    )
    console.print(
        f"[bold green]Synced {prompts_path}[/bold green]: "
        f"[bold]{total_rows}[/bold] total prompt rows "
        f"([green]{gen_count} generated[/green] in {out_dir}/, "
        f"[yellow]{total_rows - gen_count} pending[/yellow])."
    )


def cmd_add_prompt(args: argparse.Namespace) -> None:
    """Append a new prompt variant row for a card in `decks/<deck>/data/artwork-prompts.csv`."""
    prompts_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    new_row = add_prompt_to_csv(
        card=args.card,
        scene=args.scene,
        protagonist=args.protagonist,
        notes=args.notes or "",
        prompts_csv=prompts_path,
        out_dir=out_dir,
    )
    console.print(
        Panel.fit(
            f"[bold green]Added Prompt Row to {prompts_path}:[/bold green]\n"
            f"[bold]Card:[/bold] {new_row['card']}\n"
            f"[bold]Version:[/bold] v{new_row['version']} ([cyan]{new_row['art_file']}[/cyan])\n"
            f"[bold]Protagonist:[/bold] {new_row['protagonist']} "
            f"({new_row['protagonist_gender']}, {new_row['protagonist_ethnicity']}, "
            f"device={new_row['protagonist_assistive_device']})\n"
            f"[bold]Scene:[/bold] {new_row['scene']}\n"
            f"[bold]Generated in {out_dir}/:[/bold] {new_row['generated']}",
            title="New Artwork Prompt Variant",
        )
    )


def cmd_copy_candidates(args: argparse.Namespace) -> None:
    """Copy candidate (or selected) artwork PNGs from `local/raw-generations/` into `artwork/`."""
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    dest_dir = Path(args.dest_dir)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    filter_col = "selected" if args.selected_only else "candidate"
    if filter_col not in df.columns:
        raise ValueError(f"Column '{filter_col}' not found in {csv_path}")

    truthy = {"true", "yes", "1", "y", "x"}
    mask = df[filter_col].fillna("").astype(str).str.strip().str.lower().isin(truthy)
    cand_df = df[mask]

    if args.only_cards:
        cand_df = cand_df[cand_df["card"].isin(args.only_cards)]

    if cand_df.empty:
        console.print(f"[yellow]No rows marked as {filter_col}=true found in {csv_path}.[/yellow]")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        removed = 0
        for existing_png in dest_dir.glob("*.png"):
            if existing_png.name == "emblem.png":
                continue
            existing_png.unlink()
            removed += 1
        if removed:
            console.print(
                f"[cyan]Cleaned {removed} existing card artwork PNG(s) from {dest_dir}/ (preserved emblem.png)[/cyan]"
            )

    copied = 0
    missing: list[str] = []
    cards_covered: set[str] = set()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        ptask = progress.add_task(f"Copying {filter_col} PNGs to {dest_dir}/", total=len(cand_df))
        for _, row in cand_df.iterrows():
            card_name = str(row["card"]).strip()
            version_str = str(row["version"]).strip()
            art_file = (
                str(row["art_file"]).strip()
                if "art_file" in cand_df.columns
                and pd.notna(row.get("art_file"))
                and str(row["art_file"]).strip()
                else f"{card_name}-v{version_str}.png"
            )
            src_path = out_dir / art_file
            dst_path = dest_dir / art_file
            if not src_path.exists():
                missing.append(art_file)
                console.print(f"  [red][MISSING][/red] {src_path} does not exist")
            else:
                shutil.copy2(src_path, dst_path)
                copied += 1
                cards_covered.add(card_name)
            progress.advance(ptask)

    total_unique_cards = df["card"].nunique() if "card" in df.columns else len(cards_covered)
    summary = Table(title=f"Candidate Artwork Export ({dest_dir}/)", show_header=True)
    summary.add_column("Metric", style="bold")
    summary.add_column("Count", justify="right")
    summary.add_row(f"Rows marked `{filter_col}=true` in {csv_path.name}", str(len(cand_df)))
    summary.add_row("[green]Images copied to destination[/green]", str(copied))
    summary.add_row("Distinct cards covered", f"{len(cards_covered)} / {total_unique_cards}")
    if missing:
        summary.add_row(f"[red]Missing source files in {out_dir}/[/red]", str(len(missing)))
    console.print(summary)


def cmd_render_cards(args: argparse.Namespace) -> None:
    """Render TGC upload assets, Print & Play PDFs, and QA previews into `decks/<deck>/render/`."""
    paths = resolve_deck_paths(args.deck)
    cards_csv = Path(args.cards_csv) if args.cards_csv else None
    dest_dir = Path(args.render_dir) if args.render_dir else paths.render_dir
    render_deck(
        deck_root=paths.root,
        cards_csv=cards_csv,
        dest_dir=dest_dir,
        only_cards=args.only_cards,
        clean=args.clean,
        guides=args.guides,
        make_proofs=not args.no_proofs,
        make_box=not args.no_box,
        make_pnp=not args.no_pnp,
        make_shop=not args.no_shop,
    )


def cmd_check_citations(args: argparse.Namespace) -> None:
    """Validate `references.bib` against the deck CSV and preview compact & full ACM citations."""
    paths = resolve_deck_paths(args.deck)
    csv_path = Path(args.cards_csv) if args.cards_csv else find_latest_cards_csv(paths.data_dir)
    bib_path = paths.data_dir / "references.bib"

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not bib_path.exists():
        console.print(f"[yellow]No BibTeX file found at {bib_path}[/yellow]")
        console.print("Create that file using the `citation_key` values listed in the CSV, then re-run.")
        table = Table(title=f"Expected BibTeX Keys ({csv_path.name})")
        table.add_column("#", style="dim", width=4)
        table.add_column("Card", style="bold")
        table.add_column("citation_key", style="cyan")
        table.add_column("DOI", style="dim")
        for r in rows:
            table.add_row(r["card_number"], r["term"], r.get("citation_key", ""), r.get("doi", ""))
        console.print(table)
        sys.exit(1)

    bib_entries = load_bibtex(bib_path)
    issues = validate_deck_citations(rows, bib_entries)

    table = Table(title=f"ACM Citations Preview — {paths.root.name} ({len(bib_entries)} BibTeX entries)")
    table.add_column("#", style="dim", width=3)
    table.add_column("Card / Key", style="bold", width=26)
    table.add_column("Card Footer (Compact ACM)", ratio=1)
    if args.full:
        table.add_column("Website (Full ACM)", ratio=1)

    for r in rows:
        card_cit = resolve_card_citation(r, bib_entries)
        full_cit, _ = resolve_full_citation(r, bib_entries)
        key = r.get("citation_key", "")
        cell_label = f"{r['term']}\n[cyan]{key}[/cyan]"
        if args.full:
            table.add_row(r["card_number"], cell_label, card_cit, full_cit)
        else:
            table.add_row(r["card_number"], cell_label, card_cit)

    console.print(table)
    if issues:
        console.print(f"\n[yellow]Found {len(issues)} citation issue(s):[/yellow]")
        for issue in issues:
            console.print(f"  [yellow]WARN[/yellow] {issue.label}: {issue.message}")
        sys.exit(1)
    console.print(f"\n[green]All {len(rows)} cards matched cleanly against {bib_path.name}![/green]")


def cmd_export_site(args: argparse.Namespace) -> None:
    """Export deck JSON, references.bib, and web artwork into the companion website repo."""
    paths = resolve_deck_paths(args.deck)
    cards_csv = Path(args.cards_csv) if args.cards_csv else None
    site_dir = Path(args.site_dir).expanduser().resolve()
    if not site_dir.exists():
        raise SystemExit(f"Website directory does not exist: {site_dir}")
    export_site_deck(
        deck_root=paths.root,
        site_dir=site_dir,
        cards_csv=cards_csv,
        refresh_assets=args.refresh_assets,
    )


def resolve_target_deck(explicit_deck: str | None, decks_dir: Path = DECKS_DIR) -> str:
    """Resolve the target deck from --deck, $MYAI_DECK, or sole deck under `decks/`.

    Refuses to guess when multiple decks exist so commands can never accidentally target
    or overwrite the wrong volume.
    """
    if explicit_deck and explicit_deck.strip():
        return explicit_deck.strip()
    env_deck = os.environ.get("MYAI_DECK", "").strip()
    if env_deck:
        return env_deck
    available = discover_decks(decks_dir)
    if len(available) == 1:
        return available[0].name
    if not available:
        raise SystemExit(f"No decks found under '{decks_dir}/'. Pass --deck <slug> or set MYAI_DECK.")
    names = ", ".join(p.name for p in available)
    raise SystemExit(
        f"Multiple decks found ({names}). Pass --deck <slug> or set MYAI_DECK=<slug> so the wrong deck is never modified."
    )


def add_deck_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--deck",
        default=None,
        help=(
            f"Deck slug under {DECKS_DIR}/ (or explicit deck path). "
            "Required when multiple decks exist unless $MYAI_DECK is set; auto-selects when only one deck exists."
        ),
    )


def apply_deck_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve target --deck and omitted --csv, --out-dir, and --dest-dir paths."""
    if not hasattr(args, "deck"):
        return args
    args.deck = resolve_target_deck(args.deck)
    paths = resolve_deck_paths(args.deck)
    if hasattr(args, "csv") and args.csv is None:
        args.csv = str(paths.prompts_csv)
    if hasattr(args, "out_dir") and args.out_dir is None:
        args.out_dir = str(paths.output_dir)
    if hasattr(args, "dest_dir") and args.dest_dir is None:
        args.dest_dir = str(paths.artwork_dir)
    return args


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    add_deck_argument(parser)
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to the artwork prompts CSV file (default: decks/<deck>/data/artwork-prompts.csv).",
    )
    parser.add_argument(
        "--env-file",
        default=str(DEFAULT_ENV_FILE),
        help=f"Path to .env file containing GEMINI_API_KEY (default: {DEFAULT_ENV_FILE}).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory where raw generated PNG files and batch state are saved (default: decks/<deck>/local/raw-generations).",
    )
    parser.add_argument(
        "--only-cards",
        nargs="*",
        default=None,
        help="Optional list of card slugs (e.g., cognitive-surrender overreliance) to filter.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of variant version numbers to include (e.g., 1 2 3).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myai",
        description="Mind Your AI — multi-deck card artwork generator and prompt manager via the Gemini API.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 0. decks
    p_decks = subparsers.add_parser(
        "decks",
        help="List available Mind Your AI decks under decks/.",
    )
    p_decks.add_argument(
        "--decks-dir",
        default=str(DECKS_DIR),
        help=f"Root directory containing decks (default: {DECKS_DIR}).",
    )
    p_decks.set_defaults(func=cmd_decks)

    # 1. submit
    p_submit = subparsers.add_parser(
        "submit",
        help="Submit missing card artwork prompts as a Gemini Batch API job.",
    )
    add_common_arguments(p_submit)
    p_submit.add_argument(
        "--model",
        default=DEFAULT_BATCH_MODEL,
        help=(
            f"Gemini image generation model (default: {DEFAULT_BATCH_MODEL}; "
            f"use {DEFAULT_PRO_MODEL} for Nano Banana Pro)."
        ),
    )
    p_submit.add_argument(
        "--aspect-ratio",
        default=DEFAULT_ASPECT_RATIO,
        help=f"Image aspect ratio (default: {DEFAULT_ASPECT_RATIO}).",
    )
    p_submit.add_argument(
        "--image-size",
        choices=["512", "1K", "2K", "4K"],
        default=DEFAULT_IMAGE_SIZE,
        help=f"Output resolution: '1K', '2K' (~2528x1696 for 3:2), or '4K' (default: {DEFAULT_IMAGE_SIZE}).",
    )
    p_submit.add_argument(
        "--submission-mode",
        choices=["file", "inline"],
        default="file",
        help="Submit batch via uploaded JSONL 'file' (default) or 'inline' requests.",
    )
    p_submit.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Optional max number of images per batch job (defaults to all in 'file' mode, 20 in 'inline' mode).",
    )
    p_submit.add_argument(
        "--force",
        action="store_true",
        help="Resubmit even if the image already exists in output/ or is in an active batch job.",
    )
    p_submit.add_argument(
        "--no-refresh",
        action="store_true",
        help="Skip refreshing existing active batch jobs before submitting.",
    )
    p_submit.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit missing images and preview what would be submitted without calling the API.",
    )
    p_submit.set_defaults(func=cmd_submit)

    # 2. status
    p_status = subparsers.add_parser(
        "status",
        help="Check status of submitted batch job(s) and download completed PNGs to output/.",
    )
    add_common_arguments(p_status)
    p_status.add_argument(
        "--job-id",
        default=None,
        help="Optional specific batch job name (e.g., batches/abc123) to check.",
    )
    p_status.add_argument(
        "--no-download",
        action="store_true",
        help="Only check status without downloading completed images.",
    )
    p_status.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing PNG files in output/.",
    )
    p_status.set_defaults(func=cmd_status)

    # 3. monitor
    p_monitor = subparsers.add_parser(
        "monitor",
        help="Monitor active batch job(s) with a live progress bar and download results when done.",
    )
    add_common_arguments(p_monitor)
    p_monitor.add_argument(
        "--job-id",
        default=None,
        help="Optional specific batch job name (e.g., batches/abc123) to monitor.",
    )
    p_monitor.add_argument(
        "--poll-interval",
        type=float,
        default=15.0,
        help="Seconds between status polls while waiting (default: 15).",
    )
    p_monitor.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing PNG files in output/ when downloading.",
    )
    p_monitor.set_defaults(func=cmd_monitor)

    # 4. sync
    p_sync = subparsers.add_parser(
        "sync",
        help="Generate missing artwork synchronously one-by-one (supports Gemini or Imagen).",
    )
    add_common_arguments(p_sync)
    p_sync.add_argument(
        "--backend",
        choices=["gemini", "imagen"],
        default="gemini",
        help="API backend for synchronous mode (default: gemini).",
    )
    p_sync.add_argument(
        "--model",
        default=None,
        help=f"Model name (defaults to {DEFAULT_BATCH_MODEL} for gemini, {DEFAULT_IMAGEN_MODEL} for imagen).",
    )
    p_sync.add_argument(
        "--aspect-ratio",
        default=DEFAULT_ASPECT_RATIO,
        help=f"Image aspect ratio (default: {DEFAULT_ASPECT_RATIO}).",
    )
    p_sync.add_argument(
        "--image-size",
        choices=["512", "1K", "2K", "4K"],
        default=DEFAULT_IMAGE_SIZE,
        help=f"Output resolution for Gemini image models (default: {DEFAULT_IMAGE_SIZE}).",
    )
    p_sync.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to pause between synchronous API calls (default: 1.5).",
    )
    p_sync.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries per image on transient/429 errors (default: 5).",
    )
    p_sync.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even if the output PNG already exists.",
    )
    p_sync.set_defaults(func=cmd_sync)

    # 5. models
    p_models = subparsers.add_parser(
        "models",
        help="List image generation models available on your Gemini API key.",
    )
    p_models.add_argument(
        "--env-file",
        default=str(DEFAULT_ENV_FILE),
        help=f"Path to .env file containing GEMINI_API_KEY (default: {DEFAULT_ENV_FILE}).",
    )
    p_models.set_defaults(func=cmd_models)

    # 6. build-prompts
    p_build = subparsers.add_parser(
        "build-prompts",
        help="Sync and rebuild decks/<deck>/data/artwork-prompts.csv.",
    )
    add_deck_argument(p_build)
    p_build.add_argument(
        "--csv",
        default=None,
        help="Path to artwork-prompts.csv (default: decks/<deck>/data/artwork-prompts.csv).",
    )
    p_build.add_argument(
        "--out-dir",
        default=None,
        help="Output directory to check for existing generated PNGs (default: decks/<deck>/local/raw-generations).",
    )
    p_build.add_argument(
        "--rebuild-all",
        action="store_true",
        help="Re-assemble the full prompt text on all active rows even if prompt is already populated.",
    )
    p_build.set_defaults(func=cmd_build_prompts)

    # 7. add-prompt
    p_add = subparsers.add_parser(
        "add-prompt",
        help="Append a new prompt variant for a card to decks/<deck>/data/artwork-prompts.csv.",
    )
    add_deck_argument(p_add)
    p_add.add_argument(
        "--card",
        required=True,
        help="Card slug (e.g., deskilling, appropriate-reliance).",
    )
    p_add.add_argument(
        "--scene",
        required=True,
        help="Scene description (e.g., 'The woman sits on a wooden bench...').",
    )
    p_add.add_argument(
        "--protagonist",
        default=None,
        help="Optional protagonist key (auto-picks a balanced gender-matched protagonist if omitted).",
    )
    p_add.add_argument(
        "--notes",
        default="",
        help="Optional notes for this variant row.",
    )
    p_add.add_argument(
        "--csv",
        default=None,
        help="Path to artwork-prompts.csv (default: decks/<deck>/data/artwork-prompts.csv).",
    )
    p_add.add_argument(
        "--out-dir",
        default=None,
        help="Output directory to check for existing generated PNGs (default: decks/<deck>/local/raw-generations).",
    )
    p_add.set_defaults(func=cmd_add_prompt)

    # 8. copy-candidates
    p_copy = subparsers.add_parser(
        "copy-candidates",
        help="Copy candidate (or selected) card artwork PNGs from output/ into artwork/.",
    )
    add_deck_argument(p_copy)
    p_copy.add_argument(
        "--csv",
        default=None,
        help="Path to artwork-prompts.csv (default: decks/<deck>/data/artwork-prompts.csv).",
    )
    p_copy.add_argument(
        "--out-dir",
        default=None,
        help="Source directory containing generated PNGs (default: decks/<deck>/local/raw-generations).",
    )
    p_copy.add_argument(
        "--dest-dir",
        default=None,
        help="Destination directory for candidate PNGs (default: decks/<deck>/artwork).",
    )
    p_copy.add_argument(
        "--only-cards",
        nargs="*",
        default=None,
        help="Optional list of card slugs to filter.",
    )
    p_copy.add_argument(
        "--selected-only",
        action="store_true",
        help="Copy only rows marked `selected=true` instead of `candidate=true`.",
    )
    p_copy.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing *.png files in destination folder before copying.",
    )
    p_copy.set_defaults(func=cmd_copy_candidates)

    # 9. render-cards
    p_render = subparsers.add_parser(
        "render-cards",
        help="Render TGC upload assets, Print & Play PDFs, and QA previews into decks/<deck>/render/.",
    )
    add_deck_argument(p_render)
    p_render.add_argument(
        "--cards-csv",
        default=None,
        help="Path to card definitions CSV (default: latest myai-*.csv in decks/<deck>/data/).",
    )
    p_render.add_argument(
        "--render-dir",
        "--print-dir",
        dest="render_dir",
        default=None,
        help="Output directory for rendered assets (default: decks/<deck>/render).",
    )
    p_render.add_argument(
        "--only-cards",
        nargs="*",
        default=None,
        help="Optional list of card slugs or numbers (e.g. appropriate-reliance 02) to render.",
    )
    p_render.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing rendered assets in render/ before rendering.",
    )
    p_render.add_argument(
        "--guides",
        action="store_true",
        help="Overlay red trim and blue safe-zone guide lines for QA.",
    )
    p_render.add_argument(
        "--no-proofs",
        action="store_true",
        help="Skip generating contact proof sheets.",
    )
    p_render.add_argument(
        "--no-box",
        action="store_true",
        help="Skip rendering the 40-card Tarot Tuck Box print file and previews.",
    )
    p_render.add_argument(
        "--no-pnp",
        action="store_true",
        help="Skip generating home-printable Print & Play PDFs.",
    )
    p_render.add_argument(
        "--no-shop",
        action="store_true",
        help="Skip generating The Game Crafter shop graphics (backdrop, logo, shop ad, action shot).",
    )
    p_render.set_defaults(func=cmd_render_cards)

    # 10. check-citations
    p_check_cit = subparsers.add_parser(
        "check-citations",
        help="Validate decks/<deck>/data/references.bib against the deck CSV and preview ACM citations.",
    )
    add_deck_argument(p_check_cit)
    p_check_cit.add_argument(
        "--cards-csv",
        default=None,
        help="Path to card definitions CSV (default: latest myai-*.csv in decks/<deck>/data/).",
    )
    p_check_cit.add_argument(
        "--full",
        action="store_true",
        help="Also show the full website ACM citation column alongside the compact card citation.",
    )
    p_check_cit.set_defaults(func=cmd_check_citations)

    # 11. export-site
    p_export = subparsers.add_parser(
        "export-site",
        help="Export deck JSON, references.bib, and web assets into the mind-your-ai.github.io repo.",
    )
    add_deck_argument(p_export)
    p_export.add_argument(
        "--site-dir",
        default="../mind-your-ai.github.io",
        help="Path to the companion website repository (default: ../mind-your-ai.github.io).",
    )
    p_export.add_argument(
        "--cards-csv",
        default=None,
        help="Path to card definitions CSV (default: latest myai-*.csv in decks/<deck>/data/).",
    )
    p_export.add_argument(
        "--refresh-assets",
        action="store_true",
        help="Re-encode all card WebP illustrations even if they already exist in the website repo.",
    )
    p_export.set_defaults(func=cmd_export_site)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = apply_deck_defaults(parser.parse_args(argv))
    try:
        args.func(args)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
