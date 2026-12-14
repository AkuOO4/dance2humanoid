# Security policy

## Supported versions

There are no releases yet. Security fixes go to the latest commit of the default branch.

## What is in scope

- The G1 Dance Studio (`studio/`): a local web server. It listens on 127.0.0.1 only, accepts only its own Host
  headers, and needs the session token embedded in its page for every API call and media URL. Problems such as
  reaching it from another origin or machine, reading or writing files outside `data/studio/`, or running commands
  through its forms are in scope.
- The scripts in `scripts/` where they handle file names, paths or downloaded archives
  (`scripts/setup/fetch_third_party.sh` checks checksums and pinned commits).

Out of scope: vulnerabilities in third-party components (Isaac Sim, Isaac Lab, the tracker, the capture models and
their dependencies): please report those to their projects. Running the studio on a network interface, which the
docs advise against, is also out of scope.

## How to report

Please do not open a public issue. Use GitHub's private vulnerability reporting ("Report a vulnerability" on the
repository's Security tab), or email akshayks2004@gmail.com with:

- what is affected and how, with steps to reproduce;
- the commit you tested;
- what an attacker could do with it.

You should get a reply within 7 days. Once a fix is ready, the report is credited in the changelog unless you ask
not to be named.
