# 博客

[项目首页](../README.zh-CN.md) · [English](README.md) · [文章目录](posts/) · [中文模板](template/zh.md)

这里记录 AI Agent 与三维视觉研究中的实验、方法和开放问题。

**2026/12/30** · [我们为什么发起 RSI-3D](posts/2026-12-30-why-rsi-3d/zh.md) · [English](posts/2026-12-30-why-rsi-3d/en.md)

首篇文章介绍我们的长期愿景、RSI-3D Bench 首期高斯泼溅赛道，以及社区共建的开放研究项目 Agentic GS。在[交互版文章](https://rsi-3d.github.io/blog.html?lang=zh#blog/2026-12-30-why-rsi-3d)中可切换计分规则、数据集和画质指标，拖动 Garden 分隔线查看颜色校正效果。

## 写一篇文章

1. 复制[模板目录](template/)到 `blog/posts/YYYY-MM-DD-short-title/`。使用发布日期和小写英文短名。草稿目录以 `_` 开头，构建时会跳过。提交到 Git 的草稿仍对仓库读者可见。
2. 填写 `zh.md` 或 `en.md`，也可以同时提供两个版本。删除不用的译文。第一行写 `# 标题`，第二行可写 `By 作者`。首段兼作文章列表中的摘要。
3. 按[网站说明](../website/README.zh-CN.md)构建，省略 `--verify`。打开 `blog.html` 核对署名、内容、链接和语言切换。文章按日期倒序显示，只有一种语言时直接显示原文。

支持自然段、`##` 和 `###` 标题、`-` 列表、**加粗**、行内代码、围栏代码块和 HTTPS 链接。配图与文章放在同一目录，单独一行写 `![图片说明](figure.webp)`。支持 JPEG、PNG 和 WebP。网页会嵌入图片以便离线阅读，请压缩图片、确认分发权限并注明来源。

单篇文章的链接格式为 `blog.html#blog/YYYY-MM-DD-short-title`。发布后请保留目录名。
