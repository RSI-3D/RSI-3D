# 参与开放研究

[English](README.md) · [已收录项目](../community/README.zh-CN.md) · [审核说明](../../CONTRIBUTING.zh-CN.md)

### 提出研究任务

说明研究目标、约束和能够检验假设的实验。[在 GitHub 提出任务](https://github.com/RSI-3D/RSI-3D/issues/new?template=task-proposal.yml)，也可以先填写[本地模板](task-proposal.md)。

### 分享研究项目

[在 GitHub 提交项目](https://github.com/RSI-3D/RSI-3D/issues/new?template=case-study.yml)，也可以先填写[本地模板](case-study.md)。请提供固定版本的代码链接、评测协议、结果、实验记录、署名及许可说明。代码可保留在作者自己的仓库中。我们同样欢迎独立复现和有参考价值的负结果。

### 审核与收录

团队核对实验依据、可复现性、许可与署名后，将通过审核的项目合入[社区项目目录](../community/README.zh-CN.md)。项目中应区分作者自测和独立复现。进入官方榜单需要单独评测。

如希望直接提交合并请求，可在自己的分支中复制[项目模板](template/)，使用小写字母、数字和连字符命名目录。填写项目资料并在 README 中链接实验依据。请勿提交大型素材、密钥、私有数据或账号日志。

~~~bash
cp -R open-research/submissions/template open-research/community/my-project
# 在生成目录前填写 README.md 和 project.json。
python3 open-research/tools/research_index.py
./rsi open-research --community
./rsi verify
~~~

在 [project.json](template/project.json) 中，`group` 使用[研究目录](../catalog.json)中已有的主题 ID。中英文成对填写，英文在前。贡献者使用稳定的 ID 和经过确认的公开姓名。合入后，命令行、项目目录、网页和署名记录共用同一条数据。
