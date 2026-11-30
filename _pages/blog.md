---
layout: default
permalink: /blog/
title: blog
nav: true
nav_order: 2
---

<div class="post">
  <div class="header-bar">
    <h1>Blog</h1>
    <h2>Technical notes</h2>
  </div>

  <p class="lang-switch" style="text-align: right"><a href="{{ '/blog/zh/' | relative_url }}" lang="zh">中文</a> | <strong>English</strong></p>

  <ul class="post-list">
    {% for post in site.posts %}
      {% assign en = nil %}
      {% if post.ref %}{% assign en = site.en | where: "ref", post.ref | first %}{% endif %}
      <li>
        <h3>
          {% if en %}
            <a class="post-title" href="{{ en.url | relative_url }}">{{ en.title }}</a>
          {% else %}
            <a class="post-title" href="{{ post.url | relative_url }}">{{ post.title }}</a> <em>(in Chinese)</em>
          {% endif %}
        </h3>
        <p class="post-meta">{{ post.date | date: "%B %d, %Y" }}</p>
      </li>
    {% endfor %}
  </ul>
</div>
