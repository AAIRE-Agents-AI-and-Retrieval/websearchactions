import os
import tarfile

import click

from sara.common import (
    DATASETS_FOLDER,
    DEFAULT_SOURCE_SUBDIR,
    compact_record,
    get_server_registry_dir,
    iter_jsonl_records,
    write_registry_bundle,
)


@click.command(name="build")
@click.argument("prefix", type=str)
@click.option("--source-subdir", default=DEFAULT_SOURCE_SUBDIR, show_default=True,
              help="Annotated folder under datasets/<prefix>/, e.g. llm_annotated_core.")
@click.option("--output-dir", default=None,
              help="Bundle output folder. Default: the SARA server folder (~/.sara/server).")
def build(
    prefix: str,
    source_subdir: str,
    output_dir: str | None,
) -> None:
    """
    Build a distributable SARA registry bundle from llm_annotated records.
    """
    source_root = os.path.join(DATASETS_FOLDER, prefix, source_subdir)
    if not os.path.isdir(source_root):
        raise click.ClickException(f"Dataset directory not found: {source_root}")

    entries = []
    for record in iter_jsonl_records(source_root):
        compact = compact_record(record)
        if compact:
            entries.append(compact)

    resolved_output_dir = output_dir or get_server_registry_dir()
    os.makedirs(resolved_output_dir, exist_ok=True)
    write_registry_bundle(
        resolved_output_dir,
        entries=entries,
        prefix=prefix,
    )

    bundle_path = os.path.join(resolved_output_dir, "bundle.tar.gz")
    with tarfile.open(bundle_path, "w:gz") as archive:
        archive.add(os.path.join(resolved_output_dir, "registry.json"), arcname="registry.json")
        archive.add(
            os.path.join(resolved_output_dir, "search-index.json"), arcname="search-index.json"
        )
        archive.add(os.path.join(resolved_output_dir, "entries"), arcname="entries")

    click.echo(f"Built SARA registry with {len(entries)} entries")
    click.echo(f"Server bundle output: {resolved_output_dir}")
    click.echo(f"Bundle archive: {bundle_path}")
