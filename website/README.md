# RSI-3D website

[Website](https://rsi-3d.github.io/) · [Code](../README.md) · [中文](README.zh-CN.md) · [Media manifest](media.json) · [File checksums](reference.sha256)

The static site includes the homepage, the Open Research directory, the Blog and Agentic GS. The English and Chinese films on the homepage and Agentic GS page autoplay on mute and loop. Use the sound button to listen. The builder runs offline with the Python 3.10+ standard library and does not deploy the site.

## Rebuild the preview

Run from the project root. The builder reads 354 assets from the [website repository](https://github.com/RSI-3D/rsi-3d.github.io). If you already have the Lite site directory or `RSI-3D-website-media.zip`, skip the clone and pass its path to `--media`.

```bash
git clone --depth 1 https://github.com/RSI-3D/rsi-3d.github.io.git ../rsi-3d.github.io
python3 website/build.py --media ../rsi-3d.github.io --verify
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist/site
```

Open [the local homepage](http://127.0.0.1:8000/), [Open Research directory](http://127.0.0.1:8000/cases.html), [Blog](http://127.0.0.1:8000/blog.html) or [Agentic GS](http://127.0.0.1:8000/agentic-gs/). The output defaults to `dist/site`. Use `--out` with a new directory for another build. The builder verifies each media file and stages the output before moving it into place. The optional `--verify` flag compares all 420 files with the 30 December 2026 preview.

Read *Why we started RSI-3D* in [English](http://127.0.0.1:8000/blog.html#blog/2026-12-30-why-rsi-3d) or [Chinese](http://127.0.0.1:8000/blog.html?lang=zh#blog/2026-12-30-why-rsi-3d). The build embeds the interactive charts, fonts and Garden comparison in `blog.html` for offline reading.

## Sources

- Edit the page templates, scripts and styles under [src](src/). This is the Lite edition. The visualizations include fixed data snapshots such as [records.js](src/assets/records.js) and [measurements.js](src/agentic-gs/assets/measurements.js). When publishing a new cohort, update the chart snapshots alongside the archived measurements.
- The builder takes the six benchmark CSVs from [the results archive](../bench/history/gaussian-splatting/results/). The study tables come from [research records](../open-research/agentic-gs/study/) and [reproduction measurements](../open-research/agentic-gs/docs/).
- The [registry](../open-research/catalog.json) and [accepted community projects](../open-research/community/) supply the directory and contributor credits. The [tools](../open-research/tools/) check the catalog and forms.
- Follow the [Blog guide](../blog/README.md) to add a post. The build turns `blog/posts/` into `blog.html`. Omit `--verify` when adding posts or projects. It checks the original snapshot.
- Visitors can copy or save a draft in the preview. To reproduce the live site, replace `--verify` with `--pages --repository https://github.com/RSI-3D/RSI-3D`. This enables the GitHub issue forms and writes `.nojekyll`. The online blog reuses the site’s fonts and media, and loads the chart data only when readers open the article.

The homepage preview and study figures are supplied for local review. See the [project notices](../NOTICE.md) before distributing images, fonts, video or code.
