import click

from sara.cli.build import build as sara_build
from sara.cli.server import sara_server
from wsa.cli.bench import bench
from wsa.cli.coverage import coverage
from wsa.cli.dedup import dedup
from wsa.cli.evaluate import evaluate
from wsa.cli.extract import extract
from wsa.cli.fetch import fetch
from wsa.cli.fetch_sites import fetch_sites
from wsa.cli.generate import generate
from wsa.cli.llm import llm
from wsa.cli.upload_hf import upload_hf
from wsa.cli.visualize_results import visualize_results


@click.group()
def main():
    """
    WebSearchActions (WSA)

    Creating a SearchActions dataset from Schema.org web page annotations.
    """
    pass


main.add_command(bench)
main.add_command(extract)
main.add_command(generate)
main.add_command(evaluate)
main.add_command(fetch)
main.add_command(dedup)
main.add_command(coverage)
main.add_command(fetch_sites)
main.add_command(llm)
main.add_command(sara_build, name="sara-build")
main.add_command(sara_server)
main.add_command(upload_hf)
main.add_command(visualize_results)


if __name__ == "__main__":
    main()
