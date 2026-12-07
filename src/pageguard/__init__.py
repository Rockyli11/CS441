"""PageGuard: block-level detection of indirect prompt injection in web pages."""

# Load .env before anything imports torch, so settings such as CUDA_VISIBLE_DEVICES apply to
# every entry point (CLI, tests, notebooks), not only to code that happens to import paths.
from pageguard import paths as _paths  # noqa: F401
