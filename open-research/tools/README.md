# Open Research tools

[Submission guide](../submissions/README.md) · [中文投稿指南](../submissions/README.zh-CN.md)

The catalog combines [research topics](../catalog.json) with [reviewed community projects](../community/README.md). Keep public IDs stable. Add community records on a review branch and check their provenance before merging. Only merge records you intend to list. The build reads metadata without executing contributed code.

Run these commands from the repository root when updating a record or the issue forms.

~~~bash
python3 open-research/tools/research_index.py
python3 open-research/tools/forms.py
./rsi open-research --stage open --lang zh
./rsi open-research --community
./rsi verify
~~~

Rebuild the [website](../../website/README.md) to update its project and contributor lists. The source and website checksums describe the released snapshot.
