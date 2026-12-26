# Repository Guidelines

## Project Structure & Module Organization

This repository is a Jekyll blog using the Hux theme. Blog posts live in `_posts/` as dated Markdown files (`YYYY-MM-DD-slug.md`). Site-wide settings are in `_config.yml`; Liquid layouts are in `_layouts/`, reusable fragments in `_includes/`, and stylesheets in `less/` and `css/`. JavaScript source is in `js/`, static images and post assets are in `img/`, and PWA files are in `pwa/`. The generated `_site/` directory is ignored and should not be edited.

## Build, Test, and Development Commands

Install Ruby dependencies with `bundle install`. Use these commands from the repository root:

- `bundle exec jekyll serve` (or `npm start`) starts the local site at `http://localhost:4000` with live regeneration.
- `bundle exec jekyll build` performs a production-style build and catches front matter, Liquid, and Markdown errors.
- `npm install` installs the legacy Grunt toolchain; `npx grunt` rebuilds minified CSS/JavaScript after changing `less/` or unminified JS.
- `npm run dev` watches assets with Grunt while serving Jekyll.

## Coding Style & Naming Conventions

Use two-space YAML indentation and keep front matter at the top of every post. Name posts with a sortable date and lowercase slug, for example `_posts/2026-09-16-mini-deepseek.md`. Follow the surrounding Liquid, HTML, JavaScript, and LESS style rather than introducing a new formatter. Keep reusable markup in `_includes/` and page-specific structure in layouts. Preserve existing generated-file banners when editing compiled assets.

## Testing Guidelines

There is no dedicated application test suite. Treat `bundle exec jekyll build` as the required validation for content or template changes, then inspect the rendered page with `bundle exec jekyll serve`. For theme asset changes, also run `npx grunt` and check the affected page in a browser, including responsive layout when relevant.

## Commit & Pull Request Guidelines

Recent commits use short, imperative descriptions such as `add mini-deepseek post`, `fix service worker...`, and `switch ... to mermaid`. Follow that style, optionally using a clear prefix such as `feat:` or `test:`. Pull requests should explain the user-visible result, list validation commands, link related issues when applicable, and include screenshots for layout or styling changes. Keep generated `_site/` output and unrelated formatting changes out of commits.

## Content and Configuration Notes

Raw Markdown files dropped into `_posts/` without `YYYY-MM-DD-` prefixes or YAML front matter are automatically normalized during CI by `.github/scripts/generate-frontmatter.mjs` (deriving stable git-added dates, extracting and deduplicating leading `# Title`, stripping `[toc]`, and filling missing front matter fields) and `.github/scripts/rewrite-image-urls.mjs` (copying images from `_posts/` to `img/in-posts/`, resolving Obsidian `![[...]]` and relative paths). Posts may use `mermaid: true`, and the repository-wide defaults already enable post layouts, catalogs, MathJax, and Mermaid.
