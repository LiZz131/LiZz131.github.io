---
layout: default
permalink: /blog/zh/
title: 博客
lang: zh
nav: false
---

<div class="post">
  <div class="header-bar">
    <h1>博客</h1>
    <h2>技术笔记</h2>
  </div>

  <p class="lang-switch" style="text-align: right"><strong>中文</strong> | <a href="{{ '/blog/' | relative_url }}" lang="en">English</a></p>

  <ul class="post-list">
    {% for post in site.posts %}
      <li>
        <h3><a class="post-title" href="{{ post.url | relative_url }}">{{ post.title }}</a></h3>
        <p class="post-meta">{{ post.date | date: "%Y-%m-%d" }}</p>
      </li>
    {% endfor %}
  </ul>
</div>
