# Bingzhuo Li

Personal site: English calling card at `/`, Chinese notes at `/notes/`. Built with Astro. Live at https://lizz131.github.io.

## Write

- Notes: `src/content/notes/*.md`
- Essays: `src/content/essays/*.md` (the Essays nav appears only after the first one)

Front matter:

```yaml
---
title: Title
date: 2026-09-15
tags: []
draft: false
---
```

Do not put application / admission / advisor / lab information anywhere in this repository.

## Comments (Utterances)

Notes and essays use [Utterances](https://utteranc.es/): visitors sign in with GitHub and comments are stored as issues on `LiZz131/LiZz131.github.io`.

One-time setup after the repo is public:

1. Repo → **Settings → General → Features → Issues**
2. Install [utterances](https://github.com/apps/utterances) on that repo
3. Allow it to create issues labeled `comment`

Until this is done, the comment box will show an installation error.

## Run

```sh
npm install
npm run dev
```

`npm run build` writes to `dist/`. GitHub Actions deploys `main` to GitHub Pages. In the repo: **Settings → Pages → Source → GitHub Actions**.
