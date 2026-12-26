# nothin Blog

个人技术博客（[https://nothiny.github.io](https://nothiny.github.io)），基于 Jekyll 与 [Hux Blog](https://github.com/Huxpro/huxpro.github.io) 主题定制。

## 发布新文章（一步搞定）

直接把写好的原始 `.md` 文件丢进 `_posts/` 目录并推送即可（无论是在 GitHub 网页端直接上传，还是本地 `git push`）：

- **不用改文件名**：不需要手动加 `YYYY-MM-DD-` 前缀，CI 会自动按该文件首次提交到 Git 的日期归档命名（后续重构建 URL 保持不变）。
- **不用写 Front Matter**：CI 会自动完成：
  - `title`：自动提取正文开头的 `# 一级标题`（若无则用文件名），并自动去掉正文里重复的一级标题；
  - `date`：自动取首次提交时间（东八区）；
  - `header-img`：自动从 `img/` 封面池稳定分配一张封面图；
  - `tags` / `subtitle` / `tldr`：调用 DeepSeek API 自动生成并缓存（无 Key 或调用失败时自动降级为本地关键词标签 + 首段摘要，不阻断发布）；
  - 自动清理 Typora / Obsidian 残留的 `[toc]`。
- **支持只写部分配置**：如果你只想手动指定某一项（例如只写 `tags` 或 `header-img`），其余字段仍会自动补全，不会覆盖你手写的内容。
- **图片自动处理**：图片可放在 `img/in-posts/` 或直接随文章一起丢进 `_posts/`，支持标准 Markdown 相对路径、`<img>` 标签与 Obsidian `![[image.png]]` 语法，CI 会自动归位、压缩并重写为线上绝对 URL。

## 本地预览与检查

```bash
# 本地预览脚本将如何处理 _posts/ 下的原始 Markdown（不修改文件）
node .github/scripts/generate-frontmatter.mjs --dry-run
node .github/scripts/rewrite-image-urls.mjs --dry-run

# 本地运行 Jekyll（需要 Ruby & Bundler）
bundle install
bundle exec jekyll serve
```

## License

基于 [Hux Blog](https://github.com/Huxpro/huxpro.github.io)（Apache License 2.0）修改。
