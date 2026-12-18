"""Wait for the Read the Docs build of a commit and check that the docs deployed.

Used by .github/workflows/docs.yaml after every push to main. Read the Docs builds main on its own
(through its GitHub webhook); this script only watches that build through the public API, so it
needs no token. It exits 1 if the build fails or does not finish in time, or if the deployed page
does not load.

    python .github/scripts/check_readthedocs.py --project fishtank-jsw --commit <sha>
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://readthedocs.org/api/v3/projects/{project}/builds/"
# Read the Docs answers Python's default User-Agent ("Python-urllib/3.x") with 403 Forbidden.
USER_AGENT = "fishtank-docs-check (+https://github.com/jweissmanlab/fishtank)"


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=30)


def _get_json(url: str) -> dict:
    with _open(url) as response:
        return json.load(response)


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _find_build(builds: list, commit: str, version: str, since: datetime) -> dict | None:
    """The newest build of this commit; else the newest build without a commit created since `since`.

    A build that fails before checking out the code (e.g. an invalid .readthedocs.yaml) has no commit.
    """
    builds = [b for b in builds if b["version"] == version]
    for build in builds:
        if build.get("commit") == commit:
            return build
    for build in builds:
        if build.get("commit") is None and _parse_time(build["created"]) >= since:
            return build
    return None


def _print_errors(project: str, build: dict) -> None:
    if build.get("error"):
        print(f"  error: {build['error']}")
    try:
        notes = _get_json(f"{API.format(project=project)}{build['id']}/notifications/")["results"]
    except (urllib.error.URLError, KeyError, ValueError):
        return
    for note in notes:
        message = note.get("message", {})
        print(f"  {message.get('header', '')}: {message.get('body', '')}")


def main() -> int:
    """Return 0 when the build of the commit succeeded and its docs load, 1 otherwise."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", required=True, help="Read the Docs project slug")
    parser.add_argument("--commit", required=True, help="Full commit SHA that was pushed")
    parser.add_argument("--version", default="latest", help="Read the Docs version that builds this branch")
    parser.add_argument("--timeout", type=float, default=25, help="Minutes to wait for the build")
    parser.add_argument("--interval", type=float, default=30, help="Seconds between checks")
    parser.add_argument(
        "--since_minutes",
        type=float,
        default=15,
        help="Builds without a commit count if created up to this many minutes before the script started",
    )
    args = parser.parse_args()

    since = datetime.now(timezone.utc) - timedelta(minutes=args.since_minutes)
    deadline = time.monotonic() + args.timeout * 60
    url = f"{API.format(project=args.project)}?limit=25"
    build, last_state = None, None
    while time.monotonic() < deadline:
        try:
            build = _find_build(_get_json(url)["results"], args.commit, args.version, since)
        except (urllib.error.URLError, KeyError, ValueError) as error:
            print(f"Read the Docs API not reachable ({error}); retrying")
            build = None
        if build is not None:
            state = build["state"]["code"]
            if state != last_state:
                print(f"Build {build['id']} ({build['urls']['build']}): {state}")
                last_state = state
            if state in ("finished", "cancelled"):
                break
        elif last_state is None:
            print(f"Waiting for Read the Docs to start building {args.commit[:7]} ({args.version})")
            last_state = "waiting"
        time.sleep(args.interval)
    else:
        print(f"No finished Read the Docs build of {args.commit[:7]} after {args.timeout:g} min")
        return 1

    if build["state"]["code"] == "cancelled":
        print("Build was cancelled (usually superseded by a newer push); nothing to check")
        return 0
    if not build["success"]:
        print(f"Read the Docs build {build['id']} FAILED: {build['urls']['build']}")
        _print_errors(args.project, build)
        return 1

    docs_url = build["urls"]["documentation"]
    try:
        with _open(docs_url) as response:
            status = response.status
    except urllib.error.URLError as error:
        print(f"Build succeeded but {docs_url} did not load: {error}")
        return 1
    print(f"Build succeeded in {build.get('duration')} s and {docs_url} is live (HTTP {status})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
