#!/usr/bin/env node
// Zero-config Markdown preprocessor for Jekyll posts in `_posts/`.
//
// Lets you drop ANY raw `.md` file into `_posts/` without manually adding a
// `YYYY-MM-DD-` prefix, YAML front matter, or cleaning editor syntax:
//
//   1. Filename normalization:
//      - If a file lacks a `YYYY-MM-DD-` prefix, derives its stable publication
//        date from git history (first commit adding the file, Asia/Shanghai),
//        falling back to file mtime / today, and renames it to
//        `YYYY-MM-DD-<slug>.md` for Jekyll.
//   2. Content cleanup (outside fenced code blocks):
//      - Extracts the leading `# Title` (if present) and strips that duplicate
//        H1 from the body so the title does not appear twice.
//      - Removes standalone Typora/Obsidian `[toc]` lines.
//   3. Front matter completion (never overwrites user-supplied fields):
//      - Works for files with NO front matter OR PARTIAL front matter.
//      - Deterministic fields: `title`, `date`, `header-img` (stable pick from
//        top-level `img/` cover pool).
//      - LLM fields (DeepSeek API, cached in `.llm-cache/cache.json` with
//        automatic model fallback + offline keyword/excerpt fallback):
//        `tags`, `subtitle`, `tldr` (only generated when post had no front
//        matter or explicitly lacks them without manual authoring).
//
// Usage:
//   node .github/scripts/generate-frontmatter.mjs            # process _posts/
//   node .github/scripts/generate-frontmatter.mjs --dry-run  # preview only
//   node .github/scripts/generate-frontmatter.mjs --strip    # strip @generated front matter

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = process.cwd();
const POSTS_DIR = path.join(ROOT, '_posts');
const CACHE_DIR = path.join(ROOT, '.llm-cache');
const CACHE_FILE = path.join(CACHE_DIR, 'cache.json');

const DRY_RUN = process.argv.includes('--dry-run');

// Image files under img/ that should NOT be used as auto cover images.
const EXCLUDE_COVERS = new Set([
  'favicon.ico',
  'avatar.jpg',
  'avatar-about.jpg',
  '404-bg.jpg',
  'img-archive.jpg',
]);

const COVER_EXT = ['.jpg', '.jpeg', '.png', '.webp'];

const DEEPSEEK_URL = 'https://api.deepseek.com/chat/completions';
const MODELS = [
  process.env.DEEPSEEK_MODEL?.trim(),
  'deepseek-v4-flash',
  'deepseek-chat',
].filter(Boolean);
const MAX_INPUT_CHARS = 6000;
const GENERATED_MARKER = '# @generated';

// Keyword heuristics for offline fallback tags when DEEPSEEK_API_KEY is unset.
const KEYWORD_TAGS = [
  [/年终总结|年度总结|总结|复盘/i, '总结'],
  [/\b(cuda|triton|cutlass|ptx|warp|tensor core)\b/i, 'cuda'],
  [/\b(flash\s*attention|paged\s*attention|attention|mla|gqa|mqa)\b/i, 'attention'],
  [/\b(kv\s*cache|hicache|prefix\s*cache|radix)\b/i, 'kv cache'],
  [/\b(moe|mixture of experts|expert parallel)\b/i, 'moe'],
  [/\b(vllm|sglang|tensorrt|inference|decode|prefill|speculative)\b|推理/i, 'llm 推理'],
  [/\b(mlir|llvm|tvm|compiler|ir|pass|codegen)\b|编译器/i, 'ai-compiler'],
  [/\b(quantiz|fp8|int8|int4|awq|gptq)\b|量化/i, '量化'],
  [/\b(rust|cargo|tokio)\b/i, 'rust'],
  [/\b(c\+\+|cmake|gcc|clang)\b/i, 'c++'],
  [/\b(python|pytorch|torch)\b/i, 'python'],
  [/\b(agent|mcp|tool\s*call|harness)\b/i, 'agent'],
  [/\b(paper|arxiv|transformer)\b|论文/i, 'paper-reading'],
  [/徒步|爬山|旅行|游记|拍照|相机|摄影/i, '生活'],
];

function sha256(s) {
  return crypto.createHash('sha256').update(s).digest('hex');
}

function loadApiKey() {
  if (process.env.DEEPSEEK_API_KEY && process.env.DEEPSEEK_API_KEY.trim()) {
    return process.env.DEEPSEEK_API_KEY.trim();
  }
  try {
    const env = fs.readFileSync(path.join(ROOT, '.env'), 'utf8');
    for (const line of env.split(/\r?\n/)) {
      const m = line.match(/^\s*DEEPSEEK_API_KEY\s*=\s*(.+?)\s*$/);
      if (m) return m[1].replace(/^["']|["']$/g, '');
    }
  } catch {}
  return null;
}

function yamlString(s) {
  return JSON.stringify(String(s));
}

function formatDateInShanghai(date) {
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).formatToParts(date);
  const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
  const hour = map.hour === '24' ? '00' : map.hour;
  return {
    ymd: `${map.year}-${map.month}-${map.day}`,
    full: `${map.year}-${map.month}-${map.day} ${hour}:${map.minute}:${map.second} +0800`,
  };
}

function getGitAddedDate(relPath) {
  try {
    const out = execFileSync(
      'git',
      ['log', '--diff-filter=A', '--follow', '--format=%aI', '-n', '1', '--', relPath],
      { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
    if (out) {
      const d = new Date(out);
      if (!Number.isNaN(d.getTime())) return d;
    }
  } catch {}
  return null;
}

function getFallbackDate(filePath) {
  const rel = path.relative(ROOT, filePath);
  const gitDate = getGitAddedDate(rel);
  if (gitDate) return formatDateInShanghai(gitDate);
  try {
    const stat = fs.statSync(filePath);
    return formatDateInShanghai(stat.mtime);
  } catch {
    return formatDateInShanghai(new Date());
  }
}

export function sanitizeSlug(raw) {
  const cleaned = raw
    .normalize('NFKC')
    .trim()
    .replace(/[#?%&/\\:*?"<>|[\]()`'~,;!@$^+=]/g, '')
    .replace(/[\s_]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '')
    .toLowerCase();
  return cleaned || `post-${sha256(raw).slice(0, 8)}`;
}

export function slugToTitle(slug) {
  return slug
    .replace(/[-_]+/g, ' ')
    .replace(/\b[a-z]/g, (c) => c.toUpperCase())
    .trim();
}

function listMarkdownFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => f.endsWith('.md') && !f.startsWith('.') && f.toLowerCase() !== 'readme.md')
    .sort();
}

export function splitFrontMatter(content) {
  const m = content.match(/^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/);
  if (!m) return { hasFrontMatter: false, rawFm: '', body: content };
  return {
    hasFrontMatter: true,
    rawFm: m[1],
    body: content.slice(m[0].length),
  };
}

function hasFmKey(rawFm, key) {
  const re = new RegExp(`^\\s*${key}\\s*:`, 'm');
  return re.test(rawFm);
}

function getFmScalar(rawFm, key) {
  const re = new RegExp(`^\\s*${key}\\s*:\\s*(.+?)\\s*$`, 'm');
  const m = rawFm.match(re);
  if (!m) return null;
  return m[1].replace(/^["']|["']$/g, '').trim();
}

// Extract a leading `# Title` (before any prose, outside code fences) and
// optionally remove that H1 line so it doesn't duplicate the Hero title.
export function extractAndStripLeadingH1(body) {
  const lines = body.split(/\r?\n/);
  let inFence = false;
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (/^(```|~~~)/.test(trimmed)) {
      inFence = !inFence;
      break; // code block came before any H1
    }
    if (inFence) continue;
    if (trimmed === '' || /^\[toc\]$/i.test(trimmed)) continue;
    const h1 = trimmed.match(/^#\s+(.+?)\s*#*\s*$/);
    if (h1) {
      const title = h1[1].trim();
      const rest = [...lines.slice(0, i), ...lines.slice(i + 1)];
      // Trim excess leading blank lines left behind after stripping H1
      while (rest.length > 0 && rest[0].trim() === '') rest.shift();
      return { title, body: rest.join('\n') };
    }
    // First substantive non-empty line is not an H1; stop scanning for leading H1
    break;
  }
  return { title: null, body };
}

// Find any first H1 anywhere outside code fences (fallback when H1 isn't on line 1)
function findAnyH1(body) {
  const lines = body.split(/\r?\n/);
  let inFence = false;
  for (const line of lines) {
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const m = line.match(/^#\s+(.+?)\s*#*\s*$/);
    if (m) return m[1].trim();
  }
  return null;
}

export function cleanBodyArtifacts(body) {
  const lines = body.split(/\r?\n/);
  let inFence = false;
  const out = [];
  for (const line of lines) {
    if (/^\s*(```|~~~)/.test(line)) {
      inFence = !inFence;
      out.push(line);
      continue;
    }
    if (!inFence && /^\s*\[toc\]\s*$/i.test(line)) {
      continue;
    }
    out.push(line);
  }
  return out.join('\n');
}

function listCoverImages() {
  try {
    return fs
      .readdirSync(path.join(ROOT, 'img'))
      .filter((f) => COVER_EXT.includes(path.extname(f).toLowerCase()) && !EXCLUDE_COVERS.has(f))
      .sort();
  } catch {
    return [];
  }
}

function pickCoverImage(key) {
  const pool = listCoverImages();
  if (pool.length === 0) return 'img/home-bg.jpg';
  const h = crypto.createHash('sha256').update(key).digest();
  const idx = h.readUInt32BE(0) % pool.length;
  return `img/${pool[idx]}`;
}

export function inferFallbackTags(title, body) {
  const found = [];
  // Prioritize tags matched directly in the title
  for (const [re, tag] of KEYWORD_TAGS) {
    if (re.test(title) && !found.includes(tag)) {
      found.push(tag);
    }
  }
  const sample = body.slice(0, 4000);
  for (const [re, tag] of KEYWORD_TAGS) {
    if (re.test(sample) && !found.includes(tag)) {
      found.push(tag);
      if (found.length >= 3) break;
    }
  }
  return found.length ? found.slice(0, 3) : ['随笔'];
}

export function inferFallbackSubtitle(body) {
  const lines = body.split(/\r?\n/);
  let inFence = false;
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (/^(```|~~~)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence || !line) continue;
    if (/^(#{1,6}\s|!\[|<img\b|[-*+]\s|\d+\.\s|\||---+$|\[toc\]$)/i.test(line)) continue;
    const plain = line
      .replace(/^>\s*/, '')
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .replace(/[*_`~]/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    if (plain.length >= 12) {
      return plain.length > 90 ? `${plain.slice(0, 90)}…` : plain;
    }
  }
  return '';
}

function readCache() {
  try {
    return JSON.parse(fs.readFileSync(CACHE_FILE, 'utf8'));
  } catch {
    return {};
  }
}

function writeCache(cache) {
  fs.mkdirSync(CACHE_DIR, { recursive: true });
  fs.writeFileSync(CACHE_FILE, JSON.stringify(cache, null, 2));
}

async function callDeepSeek(content, apiKey) {
  let lastError = null;
  for (const model of MODELS) {
    try {
      const res = await fetch(DEEPSEEK_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({
          model,
          messages: [
            {
              role: 'system',
              content:
                '你是一名中文技术博客的编辑助手。请阅读用户提供的文章正文，输出一个 JSON 对象，包含以下字段：\n' +
                '- tags: 3~5 个简洁的技术主题标签（字符串数组，优先复用常见技术词如 llm 推理、kv cache、moe、ai-compiler、cuda、rust 等）\n' +
                '- subtitle: 一句话副标题（20~45字），准确概括文章核心问题或结论，不要用夸张营销腔\n' +
                '- tldr: 一段克制清晰的中文摘要（120~260字），概括文章的背景、方法、要点和结论\n' +
                '只输出 JSON，不要输出任何其他内容。',
            },
            { role: 'user', content: content.slice(0, MAX_INPUT_CHARS) },
          ],
          response_format: { type: 'json_object' },
          temperature: 0.3,
          max_tokens: 1200,
        }),
      });
      if (!res.ok) {
        const msg = (await res.text()).slice(0, 200);
        lastError = new Error(`DeepSeek(${model}) HTTP ${res.status}: ${msg}`);
        if (res.status === 400 || res.status === 404) continue; // try fallback model
        throw lastError;
      }
      const data = await res.json();
      const text = data.choices?.[0]?.message?.content;
      if (!text) throw new Error(`DeepSeek(${model}) returned empty content`);
      return JSON.parse(text);
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError || new Error('DeepSeek call failed');
}

function buildFrontMatter({ existingRawFm, addMarker, title, date, headerImg, tags, subtitle, tldr }) {
  const lines = ['---'];
  if (addMarker) lines.push(GENERATED_MARKER);
  if (existingRawFm) {
    lines.push(existingRawFm.trimEnd());
  }
  if (title) lines.push(`title: ${yamlString(title)}`);
  if (date) lines.push(`date: ${date}`);
  if (headerImg) lines.push(`header-img: ${yamlString(headerImg)}`);
  if (subtitle) lines.push(`subtitle: ${yamlString(subtitle)}`);
  if (tldr) lines.push(`tldr: ${yamlString(tldr)}`);
  if (tags && tags.length) {
    lines.push('tags:');
    for (const t of tags) lines.push(`  - ${yamlString(t)}`);
  }
  lines.push('---', '');
  return lines.join('\n');
}

function stripGeneratedFrontMatter(content) {
  const m = content.match(/^---\r?\n([\s\S]*?\n)---\r?\n/);
  if (!m) return content;
  if (!m[1].includes(GENERATED_MARKER)) return content;
  return content.slice(m[0].length);
}

function extractDateFromFilename(filename) {
  const m = filename.match(/^(\d{4})-(\d{2})-(\d{2})-(.+)\.md$/);
  if (!m) return null;
  return {
    ymd: `${m[1]}-${m[2]}-${m[3]}`,
    full: `${m[1]}-${m[2]}-${m[3]} 12:00:00 +0800`,
    slug: m[4],
  };
}

function extractDateFromFm(rawFm) {
  const val = getFmScalar(rawFm, 'date');
  if (!val) return null;
  const m = val.match(/^(\d{4}-\d{2}-\d{2})/);
  return m ? { ymd: m[1], full: val } : null;
}

async function generate() {
  const apiKey = loadApiKey();
  const cache = readCache();
  let cacheDirty = false;

  const files = listMarkdownFiles(POSTS_DIR);
  const usedNames = new Set(files);

  for (const originalName of files) {
    const originalPath = path.join(POSTS_DIR, originalName);
    const rawContent = fs.readFileSync(originalPath, 'utf8');
    const { hasFrontMatter, rawFm, body: initialBody } = splitFrontMatter(rawContent);

    const parsedFilename = extractDateFromFilename(originalName);
    const fmDate = hasFrontMatter ? extractDateFromFm(rawFm) : null;

    // 1. Determine final dated Jekyll filename (auto-prefix YYYY-MM-DD- if missing)
    let finalName = originalName;
    let resolvedDate = parsedFilename?.full || fmDate?.full || null;

    if (!parsedFilename) {
      const dateInfo = fmDate || getFallbackDate(originalPath);
      resolvedDate = dateInfo.full;
      const baseSlug = sanitizeSlug(originalName.replace(/\.md$/i, ''));
      let candidate = `${dateInfo.ymd}-${baseSlug}.md`;
      let seq = 2;
      while (usedNames.has(candidate) && candidate !== originalName) {
        candidate = `${dateInfo.ymd}-${baseSlug}-${seq++}.md`;
      }
      finalName = candidate;
      usedNames.add(finalName);
    }

    const finalSlug = finalName.replace(/^\d{4}-\d{2}-\d{2}-/, '').replace(/\.md$/i, '');

    // If the file already has complete front matter (title + date + header-img)
    // and already has a dated filename, leave it untouched.
    const needsTitle = !hasFrontMatter || !hasFmKey(rawFm, 'title');
    const needsDate = !hasFrontMatter || !hasFmKey(rawFm, 'date');
    const needsHeaderImg = !hasFrontMatter || !hasFmKey(rawFm, 'header-img');
    const needsTags = !hasFrontMatter || !hasFmKey(rawFm, 'tags');
    const needsSubtitle = !hasFrontMatter; // avoid altering existing manually authored posts' hero subtitle
    const needsTldr = !hasFrontMatter; // only auto-generate TL;DR for raw posts without front matter

    const renamed = finalName !== originalName;
    if (!renamed && !needsTitle && !needsDate && !needsHeaderImg && !needsTags) {
      continue;
    }

    // 2. Clean body artifacts & extract leading H1 (stripping duplicate H1 when auto-generating title)
    let body = cleanBodyArtifacts(initialBody);
    let extractedTitle = null;
    if (needsTitle) {
      const h1Res = extractAndStripLeadingH1(body);
      if (h1Res.title) {
        extractedTitle = h1Res.title;
        body = h1Res.body;
      } else {
        extractedTitle = findAnyH1(body);
      }
    }

    const title = needsTitle
      ? extractedTitle || slugToTitle(originalName.replace(/^\d{4}-\d{2}-\d{2}-/, '').replace(/\.md$/i, ''))
      : null;
    const date = needsDate ? resolvedDate || getFallbackDate(originalPath).full : null;
    const headerImg = needsHeaderImg ? pickCoverImage(finalSlug) : null;

    // 3. Generate tags / subtitle / tldr (LLM with cache + deterministic offline fallback)
    let tags = [];
    let subtitle = '';
    let tldr = '';

    if (needsTags || needsSubtitle || needsTldr) {
      const hash = sha256(body);
      const cached = cache[finalName] || cache[originalName];
      if (cached && cached.hash === hash) {
        tags = needsTags ? cached.tags || [] : [];
        subtitle = needsSubtitle ? cached.subtitle || '' : '';
        tldr = needsTldr ? cached.tldr || '' : '';
      } else if (apiKey && !DRY_RUN) {
        try {
          const r = await callDeepSeek(`# ${title || ''}\n\n${body}`, apiKey);
          const genTags = Array.isArray(r.tags)
            ? r.tags.filter((t) => typeof t === 'string' && t.trim()).map((t) => t.trim()).slice(0, 5)
            : [];
          const genSubtitle = typeof r.subtitle === 'string' ? r.subtitle.trim() : '';
          const genTldr = typeof r.tldr === 'string' ? r.tldr.trim() : '';
          cache[finalName] = { hash, tags: genTags, subtitle: genSubtitle, tldr: genTldr };
          cacheDirty = true;
          tags = needsTags ? genTags : [];
          subtitle = needsSubtitle ? genSubtitle : '';
          tldr = needsTldr ? genTldr : '';
          console.log(`  ✨ LLM fields generated for ${finalName}`);
        } catch (e) {
          console.error(`  ⚠️ DeepSeek failed for ${finalName}: ${e.message}; using offline fallback`);
          tags = needsTags ? inferFallbackTags(title || '', body) : [];
        }
      } else {
        tags = needsTags ? inferFallbackTags(title || '', body) : [];
        if (!apiKey && !DRY_RUN) {
          console.warn(`  ℹ️ no DEEPSEEK_API_KEY; using offline fallback metadata for ${finalName}`);
        }
      }
    }

    const fm = buildFrontMatter({
      existingRawFm: hasFrontMatter ? rawFm : '',
      addMarker: !hasFrontMatter,
      title,
      date,
      headerImg,
      tags: tags.length ? tags : null,
      subtitle: subtitle || null,
      tldr: tldr || null,
    });

    const finalPath = path.join(POSTS_DIR, finalName);
    if (DRY_RUN) {
      console.log(
        `  • [dry-run] ${originalName}${renamed ? ` -> ${finalName}` : ''} | title=${JSON.stringify(title || getFmScalar(rawFm, 'title'))} | date=${date || fmDate?.full || '(kept)'} | tags=${JSON.stringify(tags)}`,
      );
    } else {
      fs.writeFileSync(finalPath, `${fm}\n${body.replace(/^\n+/, '')}`);
      if (renamed) {
        fs.unlinkSync(originalPath);
      }
      console.log(`  ✓ ${originalName}${renamed ? ` -> ${finalName}` : ''} (title=${JSON.stringify(title || '(kept)')})`);
    }
  }

  if (cacheDirty && !DRY_RUN) writeCache(cache);
}

function strip() {
  for (const f of listMarkdownFiles(POSTS_DIR)) {
    const file = path.join(POSTS_DIR, f);
    const content = fs.readFileSync(file, 'utf8');
    const stripped = stripGeneratedFrontMatter(content);
    if (stripped !== content) {
      fs.writeFileSync(file, stripped);
      console.log(`  ↺ stripped ${f}`);
    }
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  if (process.argv.includes('--strip')) {
    strip();
  } else {
    generate().catch((e) => {
      console.error(e);
      process.exit(1);
    });
  }
}
