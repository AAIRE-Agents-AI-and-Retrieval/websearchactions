import click

from sara.common import prompt_login


@click.command(name="login")
@click.option("--agent-id", type=str, default=None)
@click.option("--api-key", type=str, default=None)
def login(agent_id: str | None, api_key: str | None) -> None:
    """
    Persist local SARA client credentials for authenticated sync.
    """
    prompt_login(agent_id=agent_id, api_key=api_key)
