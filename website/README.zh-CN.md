# RSI-3D 网站

[网站](https://rsi-3d.github.io/?lang=zh) · [项目仓库](../README.zh-CN.md) · [English](README.md) · [素材清单](media.json) · [文件校验值](reference.sha256)

轻量版包含项目首页、开放研究目录、博客和 Agentic GS 专页。首页与 Agentic GS 的中英文宣传片默认静音循环播放，可手动打开声音。使用 Python 3.10 及以上版本的标准库即可离线构建，脚本不会部署网站。

## 复现预览版

从项目根目录运行以下命令。构建脚本从[网站仓库](https://github.com/RSI-3D/rsi-3d.github.io)读取 354 份素材。已有 Lite 站点目录或 `RSI-3D-website-media.zip` 时，可以跳过下载，把 `--media` 改为本地路径。

```bash
git clone --depth 1 https://github.com/RSI-3D/rsi-3d.github.io.git ../rsi-3d.github.io
python3 website/build.py --media ../rsi-3d.github.io --verify
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist/site
```

打开[本地首页](http://127.0.0.1:8000/?lang=zh)、[开放研究目录](http://127.0.0.1:8000/cases.html?lang=zh)、[博客](http://127.0.0.1:8000/blog.html?lang=zh)或 [Agentic GS](http://127.0.0.1:8000/agentic-gs/?lang=zh)。脚本先校验全部 354 份素材，完成构建后再写入 `dist/site`。通过 `--out` 指定新的输出目录。`--verify` 会逐文件核对 2026 年 12 月 30 日预览版的 420 个文件。

直接打开[中文首篇](http://127.0.0.1:8000/blog.html?lang=zh#blog/2026-12-30-why-rsi-3d)或[英文首篇](http://127.0.0.1:8000/blog.html#blog/2026-12-30-why-rsi-3d)。构建时会把交互图表、字体和 Garden 对照图嵌入 `blog.html`，本地阅读无需联网。

## 维护网站

- [src](src/) 存放页面模板、交互脚本和样式。图表使用轻量版的数据快照，例如 [records.js](src/assets/records.js) 和 [measurements.js](src/agentic-gs/assets/measurements.js)。增加模型或更新榜单时应一起更新图表快照和测量记录。
- 六份评测 CSV 直接来自[历史归档](../bench/history/gaussian-splatting/results/)。项目数据来自[研究过程](../open-research/agentic-gs/study/)和[复现记录](../open-research/agentic-gs/docs/)。
- [项目注册表](../open-research/catalog.json)和[已收录社区项目](../open-research/community/)共同生成目录和署名记录。[维护工具](../open-research/tools/)负责目录与表单校验。
- 按[博客指南](../blog/README.zh-CN.md)添加文章。网站会从 `blog/posts/` 生成 `blog.html`。增补文章或项目时请省略 `--verify`，该选项仅用于复现原始快照。
- 预览版支持复制或下载草稿。复现官网时，将 `--verify` 换成 `--pages --repository https://github.com/RSI-3D/RSI-3D`，即可启用 GitHub 投稿表单，并生成 `.nojekyll`。在线博客复用网站字体与媒体，打开文章时再加载图表数据。

正式分发前请核对[项目许可和署名](../NOTICE.md)，图片、视频和字体应单独确认展示及分发范围。
