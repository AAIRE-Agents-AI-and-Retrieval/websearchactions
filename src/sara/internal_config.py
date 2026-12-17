"""Internal SARA deployment settings.

Set DEFAULT_SOURCE_URL to the base URL of a published SARA bundle directory.
Example: "https://example.org/sara/"

This value is packaged as a default. On first use, SARA writes it into the
user-local runtime config at ~/.sara/config.json, where they can be changed
without editing the installed package files.
"""

DEFAULT_SOURCE_URL = ""
