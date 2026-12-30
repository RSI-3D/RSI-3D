# Repository figures

These are static views of the [Lite website](../README.md) for the English and Chinese project READMEs. The interactive site and its 419-file reference build are independent of this directory. Neither the website media pack nor a browser is required to read the project documentation.

| Figure | Source and interpretation |
| --- | --- |
| Findings | [Summary analysis](../../bench/history/gaussian-splatting/rsi3d/findings.py) and [paired measurements](../../bench/history/gaussian-splatting/results/evidence.csv). The examples use GPT-6.3 Astra’s FreeTimeGS and FastGS submissions. |
| Cost | The project and benchmark READMEs share [these plots](../../bench/docs/gaussian-splatting/figures/). Their default policy retains measured results that missed a constraint. |
| Gallery | The FastGS training example uses the [website’s scene records](../src/assets/records.js) for GPT-6.3 Astra. The three paired bars are development scenes. The aggregate test number comes from different scenes. |
| Leaderboard | The [eleven scores and costs](../../bench/history/gaussian-splatting/results/frontier.csv) and [88 hidden results](../../bench/history/gaussian-splatting/results/results.csv) determine the order and highlights. The mobile view shows the overall ranking. The full image and task values are linked below it. |
| Trajectories | The eight pairs of desktop and narrow SVG charts per language come from the [site plot](../src/assets/bench.js). Each step records a new best qualifying [development result](../../bench/history/gaussian-splatting/results/trajectories.csv). These are separate from the hidden-test measurements. |
| Protocol | [Evaluation rules](../../bench/docs/gaussian-splatting/PROTOCOL.md). |
| Open Research | The illustration uses the [Agentic GS Garden cover](../../open-research/agentic-gs/NOTICE.md#figures). The plots in the expandable section come from the project’s [reconstruction and compression figures](../../open-research/agentic-gs/docs/figures/). |

The previews use the [site credits](../src/credits.txt) and the [chart credits](../../bench/docs/gaussian-splatting/notices/README-graphics.txt), including Lobe Icons. Retain the corresponding notices with the figures. See the [project notices](../../NOTICE.md) for scope.

If the cohort changes, refresh both languages and check every score, pass indicator, best qualifying value and trajectory endpoint against the matching CSVs before updating the release manifest.
