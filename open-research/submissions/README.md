# Submit to Open Research

[中文](README.zh-CN.md) · [Accepted projects](../community/README.md) · [Review guidelines](../../CONTRIBUTING.md)

### Propose a task

Describe the goal, constraints and a test that could disprove your idea. [Open a task proposal](https://github.com/RSI-3D/RSI-3D/issues/new?template=task-proposal.yml) or [draft it locally](task-proposal.md).

### Share a research project

[Open a project submission](https://github.com/RSI-3D/RSI-3D/issues/new?template=case-study.yml) or [draft it locally](case-study.md). Include a fixed code revision, evaluation protocol, results, experiment history, credits and terms. You can keep the implementation in your own repository. Independent replications and informative failures are welcome.

### After review

The team merges accepted projects into [open-research/community](../community/README.md). Review covers the evidence, reproducibility, permissions and attribution. Each record indicates who measured the result. Official leaderboard entries require a separate evaluation.

To prepare a pull request, copy the [template](template/) into a new directory on your branch. Use a short lowercase identifier with hyphens. Replace the example fields and link the supporting material in the README. Keep large assets, credentials, private inputs and account logs out of the repository.

~~~bash
cp -R open-research/submissions/template open-research/community/my-project
# Edit README.md and project.json before generating the index.
python3 open-research/tools/research_index.py
./rsi open-research --community
./rsi verify
~~~

In [project.json](template/project.json), set `group` to a topic ID in the [catalog](../catalog.json). Supply English first and Chinese second. Reuse a contributor’s existing ID and approved public profile. The CLI, project index, website and credits read the same record.
