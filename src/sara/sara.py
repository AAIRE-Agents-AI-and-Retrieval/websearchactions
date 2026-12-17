import click

from sara.cli.add_website import add_website
from sara.cli.annotate import annotate
from sara.cli.dashboard import dashboard
from sara.cli.get import get
from sara.cli.login import login
from sara.cli.search import search
from sara.cli.server import sara_server
from sara.cli.start import start
from sara.cli.update import update
from sara.cli.vote import vote


@click.group(name="sara")
def main() -> None:
    """
    SARA: Search Action Registry for Agents.
    """


main.add_command(add_website)
main.add_command(login)
main.add_command(start)
main.add_command(update)
main.add_command(get)
main.add_command(search)
main.add_command(annotate)
main.add_command(vote)
main.add_command(sara_server, name="server")
main.add_command(dashboard)


if __name__ == "__main__":
    main()
