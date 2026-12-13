"""NL2XQuery: SQL knowledge transfer to MQL, Cypher and Elasticsearch Query DSL."""
import os as _os

# transformers >= 5 fetches optional "hub kernels" (e.g. kernels-community/rotary)
# from the Hugging Face Hub on every model load when the `kernels` package is
# installed. They only speed things up, and anonymous requests from shared cloud
# IPs get rate-limited (HTTP 429). Off by default; export USE_HUB_KERNELS=1 to use them.
_os.environ.setdefault("USE_HUB_KERNELS", "0")

__version__ = "0.1.0"
