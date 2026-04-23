"""Command-line entry point for running the MV2026 pipeline."""

import asyncio
import json
from pathlib import Path

import click

from src.config import load_config
from src.models import CaseInput, CaseMetadata
from src.pipeline import run_pipeline

MEDIA_EXTENSIONS = {
    ".avi",
    ".bmp",
    ".flv",
    ".gif",
    ".jpeg",
    ".jpg",
    ".mkv",
    ".mov",
    ".mp4",
    ".png",
    ".tiff",
    ".webm",
    ".webp",
    ".wmv",
}


def _is_media_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS


def _discover_media_path(case_dir: Path) -> Path:
    media_dir = case_dir / "media"
    if media_dir.exists():
        return media_dir

    media_files = [
        path
        for path in case_dir.iterdir()
        if path.name != "metadata.json" and _is_media_file(path)
    ]
    if len(media_files) == 1:
        return media_files[0]
    if media_files:
        return case_dir
    raise FileNotFoundError(f"No media found in case directory: {case_dir}")


def load_case_input(case_dir: str | Path) -> CaseInput:
    """Load a case directory containing metadata.json and media assets."""
    case_dir = Path(case_dir)
    metadata_path = case_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {case_dir}")

    raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"metadata.json must contain a JSON object: {metadata_path}")

    external_clues = raw.pop("external_clues", [])
    case_id = str(raw.pop("case_id", case_dir.name))
    extra = raw.pop("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("'extra' in metadata.json must be an object")

    metadata_fields = {
        "title",
        "location",
        "category",
        "violence_level",
        "description",
        "social_media_link",
    }
    metadata_kwargs = {field: raw.pop(field) for field in list(metadata_fields) if field in raw}
    metadata = CaseMetadata(**metadata_kwargs, extra={**extra, **raw})

    media_path = _discover_media_path(case_dir)
    return CaseInput(
        case_id=case_id,
        media_path=media_path,
        metadata=metadata,
        external_clues=external_clues,
    )


def _discover_case_dirs(cases_dir: str | Path) -> list[Path]:
    cases_dir = Path(cases_dir)
    return sorted(
        path for path in cases_dir.iterdir()
        if path.is_dir() and (path / "metadata.json").exists()
    )


@click.command()
@click.option(
    "--case",
    "case_path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Path to a single case directory.",
)
@click.option(
    "--cases-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Path to a directory containing multiple case directories.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("config/default.yaml"),
    show_default=True,
    help="Path to pipeline YAML config.",
)
@click.option(
    "--output",
    "output_dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Override output directory for generated reports.",
)
def cli(
    case_path: Path | None,
    cases_dir: Path | None,
    config_path: Path,
    output_dir: Path | None,
) -> None:
    """Run the MV2026 pipeline on one case or a directory of cases."""
    if bool(case_path) == bool(cases_dir):
        raise click.UsageError("Provide exactly one of --case or --cases-dir.")

    config = load_config(config_path)
    if output_dir is not None:
        config = config.override(output_dir=output_dir)

    case_dirs = [case_path] if case_path is not None else _discover_case_dirs(cases_dir)
    if not case_dirs:
        raise click.ClickException("No case directories with metadata.json were found.")

    for current_case_dir in case_dirs:
        try:
            case_input = load_case_input(current_case_dir)
            state = asyncio.run(run_pipeline(case_input, config))
        except Exception as exc:
            raise click.ClickException(f"Failed to process {current_case_dir}: {exc}") from exc

        verdict = state.report.verdict.value if state.report else "UNKNOWN"
        click.echo(f"{case_input.case_id}: {verdict}")


if __name__ == "__main__":
    cli()
