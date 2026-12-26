#!/usr/bin/env node
// Normalizes and rewrites local image references in `_posts/*.md`:
//   1. Copies any image files dropped directly into `_posts/` (or subfolders
//      like `_posts/assets/`) into `img/in-posts/` so Jekyll serves them.
//   2. Converts Obsidian wiki-links `![[image.png]]` into standard Markdown.
//   3. Rewrites local `img/...`, `../img/...`, `./foo.png`, or bare `foo.png`
//      references (when found in `img/in-posts/` or `img/`) to the deployed
//      site's absolute image URL (`https://nothiny.github.io/img/...`).
//
// Front matter is intentionally left untouched because the theme expects
// `header-img` to be a site-relative path (or explicit https URL).

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = process.cwd();
const POSTS_DIR = path.join(ROOT, '_posts');
const IMG_DIR = path.join(ROOT, 'img');
const IN_POSTS_DIR = path.join(IMG_DIR, 'in-posts');
const CONFIG_FILE = path.join(ROOT, '_config.yml');
const DRY_RUN = process.argv.includes('--dry-run');
const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.avif']);

function siteUrl() {
  if (process.env.SITE_URL?.trim()) {
    return process.env.SITE_URL.trim().replace(/\/$/, '');
  }

  const config = fs.readFileSync(CONFIG_FILE, 'utf8');
  const match = config.match(/^url:\s*["']?([^\s"'#]+)["']?\s*(?:#.*)?$/m);
  if (!match) throw new Error('SITE_URL is unset and _config.yml has no url setting');
  return match[1].replace(/\/$/, '');
}

function splitFrontMatter(content) {
  const match = content.match(/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/);
  if (!match) return ['', content];
  return [match[0], content.slice(match[0].length)];
}

// Collect any image files placed directly inside `_posts/` (including subdirectories)
// and copy them to `img/in-posts/` so GitHub Pages serves them reliably.
function collectImagesFromPostsDir() {
  const copied = new Map(); // relative path under _posts/ or basename -> img/in-posts/<name>
  if (!fs.existsSync(POSTS_DIR)) return copied;

  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (IMAGE_EXTS.has(path.extname(entry.name).toLowerCase())) {
        const relFromPosts = path.relative(POSTS_DIR, full).replace(/\\/g, '/');
        const destName = entry.name;
        const destPath = path.join(IN_POSTS_DIR, destName);
        if (!DRY_RUN) {
          fs.mkdirSync(IN_POSTS_DIR, { recursive: true });
          fs.copyFileSync(full, destPath);
        }
        copied.set(relFromPosts, `in-posts/${destName}`);
        copied.set(entry.name, `in-posts/${destName}`);
        console.log(`  ${DRY_RUN ? '• would copy' : '✓ copied'} _posts/${relFromPosts} -> img/in-posts/${destName}`);
      }
    }
  }

  walk(POSTS_DIR);
  return copied;
}

function resolveRelativeImage(rawTarget, copiedMap) {
  const target = rawTarget.trim().replace(/^<|>$/g, '');
  if (!target || /^(https?:|data:|#|\/\/)/i.test(target)) return null;

  // Already references img/...
  const imgMatch = target.match(/^(?:(?:\.\.?\/)|\/)*img\/(.+)$/);
  if (imgMatch) return imgMatch[1];

  const normalized = target.replace(/^(?:\.\/)+/, '').replace(/^\/+/, '');
  if (copiedMap.has(normalized)) return copiedMap.get(normalized);

  const base = path.basename(normalized);
  if (copiedMap.has(base)) return copiedMap.get(base);

  if (fs.existsSync(path.join(IN_POSTS_DIR, normalized))) return `in-posts/${normalized}`;
  if (fs.existsSync(path.join(IN_POSTS_DIR, base))) return `in-posts/${base}`;
  if (fs.existsSync(path.join(IMG_DIR, normalized))) return normalized;

  return null;
}

export function rewritePost(content, imageBaseUrl, copiedMap = new Map()) {
  const [frontMatter, body] = splitFrontMatter(content);
  const absoluteImgRoot = `${imageBaseUrl}/img/`;
  let inFence = false;

  const rewrittenBody = body
    .split(/(?<=\n)/)
    .map((line) => {
      if (/^\s*(```|~~~)/.test(line)) {
        inFence = !inFence;
        return line;
      }
      if (inFence) return line;

      // 1. Obsidian wiki-link images: ![[foo.png]] or ![[foo.png|caption]]
      let updated = line.replace(/!\[\[([^\]|]+?)(?:\|([^\]]*))?\]\]/g, (whole, target, alt) => {
        const resolved = resolveRelativeImage(target, copiedMap);
        if (!resolved) return whole;
        const label = (alt || path.basename(target, path.extname(target))).trim();
        return `![${label}](${absoluteImgRoot}${resolved})`;
      });

      // 2. Standard Markdown images: ![alt](path "optional title")
      updated = updated.replace(
        /(!\[[^\]]*\]\(\s*)(<?[^)\s]+>?)([^)]*\))/g,
        (whole, prefix, rawUrl, suffix) => {
          const resolved = resolveRelativeImage(rawUrl, copiedMap);
          if (!resolved) return whole;
          return `${prefix}${absoluteImgRoot}${resolved}${suffix}`;
        },
      );

      // 3. HTML <img> tags with quoted src attributes
      updated = updated.replace(
        /(<img\b[^>]*?\bsrc\s*=\s*["'])([^"']+)(["'])/gi,
        (whole, prefix, rawUrl, suffix) => {
          const resolved = resolveRelativeImage(rawUrl, copiedMap);
          if (!resolved) return whole;
          return `${prefix}${absoluteImgRoot}${resolved}${suffix}`;
        },
      );

      return updated;
    })
    .join('');

  return frontMatter + rewrittenBody;
}

function main() {
  const baseUrl = siteUrl();
  const copiedMap = collectImagesFromPostsDir();
  const posts = fs
    .readdirSync(POSTS_DIR)
    .filter((name) => name.endsWith('.md'))
    .sort();

  let changedFiles = 0;
  for (const name of posts) {
    const file = path.join(POSTS_DIR, name);
    const content = fs.readFileSync(file, 'utf8');
    const rewritten = rewritePost(content, baseUrl, copiedMap);
    if (rewritten === content) continue;

    changedFiles += 1;
    if (!DRY_RUN) fs.writeFileSync(file, rewritten);
    console.log(`  ${DRY_RUN ? '• would rewrite' : '✓ rewrote'} ${name}`);
  }

  console.log(
    `${DRY_RUN ? 'Would rewrite' : 'Rewrote'} ${changedFiles} post(s) with image root ${baseUrl}/img/`,
  );
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main();
}
