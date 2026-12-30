# Blog

[RSI-3D](../README.md) · [中文](README.zh-CN.md) · [Posts](posts/) · [Post template](template/en.md)

Research notes on AI agents and 3D vision.

**2026/12/30** · [Why we started RSI-3D](posts/2026-12-30-why-rsi-3d/en.md) · [中文](posts/2026-12-30-why-rsi-3d/zh.md)

Our first post introduces the open research initiative, the Gaussian Splatting track of RSI-3D Bench and our first Open Research project, Agentic GS. [Read the interactive article](https://rsi-3d.github.io/blog.html#blog/2026-12-30-why-rsi-3d) to switch scoring policies, datasets and quality metrics and to compare the Garden renderings with a slider.

## Write a post

1. Copy [the template](template/) to `blog/posts/YYYY-MM-DD-short-title/`. Use the publication date and a short lowercase slug. Start a draft folder with `_` to exclude it from the site. Drafts in Git are still visible to repository readers.
2. Edit `en.md`, `zh.md` or both. Delete any unused translation. Start with `# Title`, optionally add `By Author` on the next line, then write a short opening paragraph. It doubles as the summary in the post list.
3. [Build the site](../website/README.md) without `--verify` and open `blog.html`. Check the title, byline, links and language switch. Newest posts appear first. A missing translation falls back to the available language.

The builder accepts paragraphs, `##` and `###` headings, `-` lists, **bold** text, inline code, fenced code blocks and HTTPS links. For an illustration, place a JPEG, PNG or WebP beside the post and put `![Description](figure.webp)` on a line of its own. Use small files you can redistribute and credit the source. The website embeds these images for offline reading.

Share a direct link using `blog.html#blog/YYYY-MM-DD-short-title`. Keep the folder name stable once published.
