# Bingzhuo Li

学术个人主页，基于 [al-folio](https://github.com/alshedivat/al-folio) v1.2。线上地址：https://lizz131.github.io

## 内容在哪里改

| 内容 | 文件 |
|---|---|
| 首页简介 | `_pages/about.md` |
| 联系方式 | `_data/socials.yml` |
| 博客文章（中文） | `_posts/YYYY-MM-DD-title.md` |
| 博客文章（英文） | `_en/title.md` |
| 照片 | `assets/img/prof_pic.jpg`，并在 `about.md` 打开 `profile` |
| 动态 | `_news/`，并在 `about.md` 打开 `announcements` |
| 论文 | `_bibliography/papers.bib`（`selected = {true}` 的会显示在首页） |
| 项目 | `_projects/`，另需加 `_pages/projects.md` |
| 站点配置 | `_config.yml` |

## 双语文章

中英两版用同一个 `ref` 配对。两个文件的 front matter 都写 `ref: my-post`（英文版另加 `lang: en` 和 `date`），正文第一行写：

```liquid
{% include lang_switch.liquid ref="my-post" current="zh" %}
```

英文版把 `current` 改为 `"en"`。只有中文版时不要加这一行。

博客目前不在导航和站内搜索中显示，文章链接仍可直接访问；恢复时把 `_pages/blog.md` 设为 `nav: true`、`nav_order: 2`，并把 `_config.yml` 的 `posts_in_search` 改回 `true`。

列表页分语言：`/blog/` 是英文列表，`/blog/zh/` 是中文列表。列表以 `_posts` 为准，没有英文版的文章在英文列表里标注 (in Chinese)；只写英文版不会出现在列表里。

## 本地预览

需要 Ruby 和 Bundler。依赖和缓存都装在本目录的 `.local\`。

```powershell
.\serve.ps1        # http://localhost:4000
.\serve.ps1 build  # 只构建到 _site\
```

推送 `main` 后由 GitHub Actions 构建并部署到 GitHub Pages。

## 公开内容的原则

仓库和网站都是公开的。导师、实验室、研究经历可以写，前提是相关人同意；未公开的研究结果、在投论文细节和申请材料草稿不放进仓库。
