#!/usr/bin/env python3
"""Serve generated Go-Browse preference trees in a small inspection UI."""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

from go_browse_paths import DEFAULT_GO_BROWSE_ROOT, DEFAULT_PREFERENCE_TREES_DIR


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Go-Browse Preference Tree Viewer</title>
  <style>
    :root {
      --bg: #f4f0e8;
      --panel: #fffdf8;
      --panel-2: #f2ebe0;
      --ink: #1f1a16;
      --muted: #6f6254;
      --border: #d6c7b6;
      --accent: #af4d26;
      --accent-soft: #f4d7c8;
      --ok: #2a6f4f;
      --warn: #8b5e34;
      --shadow: 0 14px 36px rgba(79, 53, 31, 0.08);
      --radius: 18px;
      --mono: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      --sans: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
    }

    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      font-family: var(--sans);
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(175, 77, 38, 0.14), transparent 32%),
        radial-gradient(circle at top right, rgba(42, 111, 79, 0.12), transparent 24%),
        linear-gradient(180deg, #f7f1e6 0%, var(--bg) 100%);
    }

    .shell {
      display: grid;
      grid-template-columns: 360px minmax(0, 1fr);
      min-height: 100vh;
      gap: 20px;
      padding: 20px;
    }

    .panel {
      background: rgba(255, 253, 248, 0.94);
      border: 1px solid rgba(214, 199, 182, 0.82);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      backdrop-filter: blur(8px);
    }

    .sidebar {
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .sidebar-head, .detail-head {
      padding: 22px 22px 18px;
      border-bottom: 1px solid var(--border);
    }

    .title {
      margin: 0;
      font-size: 1.4rem;
      letter-spacing: 0.02em;
    }

    .subtitle {
      margin: 8px 0 0;
      color: var(--muted);
      font-size: 0.95rem;
      line-height: 1.45;
    }

    .filters {
      display: grid;
      gap: 10px;
      padding: 18px 22px;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(242, 235, 224, 0.9), rgba(255, 253, 248, 0.7));
    }

    .filter-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    label {
      display: grid;
      gap: 6px;
      font-size: 0.86rem;
      color: var(--muted);
    }

    input, select {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      background: #fffaf2;
      color: var(--ink);
      font: inherit;
    }

    .task-list {
      overflow: auto;
      padding: 10px;
    }

    .task-row {
      border: 1px solid transparent;
      border-radius: 14px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: rgba(242, 235, 224, 0.5);
      cursor: pointer;
      transition: transform 120ms ease, border-color 120ms ease, background 120ms ease;
    }

    .task-row:hover {
      transform: translateY(-1px);
      border-color: var(--border);
      background: rgba(255, 248, 238, 0.95);
    }

    .task-row.active {
      border-color: rgba(175, 77, 38, 0.34);
      background: linear-gradient(135deg, rgba(244, 215, 200, 0.96), rgba(255, 250, 242, 0.98));
    }

    .task-row h3 {
      margin: 0 0 8px;
      font-size: 1rem;
      line-height: 1.3;
    }

    .pill-row, .stats-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(31, 26, 22, 0.06);
      color: var(--muted);
      font-size: 0.76rem;
    }

    .detail {
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .detail-body {
      overflow: auto;
      padding: 22px;
      min-height: 0;
    }

    .hero {
      display: grid;
      gap: 14px;
      padding: 0 0 20px;
      border-bottom: 1px solid var(--border);
    }

    .hero h2 {
      margin: 0;
      font-size: 1.7rem;
      line-height: 1.2;
    }

    .hero-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .stat-card {
      min-width: 140px;
      padding: 12px 14px;
      border: 1px solid var(--border);
      border-radius: 14px;
      background: rgba(242, 235, 224, 0.55);
    }

    .stat-card strong {
      display: block;
      font-size: 1.05rem;
      color: var(--ink);
    }

    .stat-card span {
      color: var(--muted);
      font-size: 0.8rem;
    }

    .step-card {
      margin-top: 22px;
      padding: 18px;
      border: 1px solid var(--border);
      border-radius: 18px;
      background: rgba(255, 253, 248, 0.86);
    }

    .step-head {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: baseline;
      margin-bottom: 14px;
    }

    .step-head h3 {
      margin: 0;
      font-size: 1.1rem;
    }

    .action {
      padding: 12px 14px;
      border-radius: 14px;
      background: rgba(244, 215, 200, 0.56);
      border: 1px solid rgba(175, 77, 38, 0.18);
      font-family: var(--mono);
      font-size: 0.88rem;
      overflow-wrap: anywhere;
    }

    .action-meaning {
      margin-top: 8px;
      color: var(--muted);
      font-size: 0.86rem;
      line-height: 1.45;
    }

    .action-meaning strong {
      color: var(--ink);
      font-weight: 700;
    }

    .image-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
      margin-top: 14px;
    }

    .image-panel {
      display: grid;
      gap: 10px;
      padding: 14px;
      border-radius: 16px;
      background: var(--panel-2);
      border: 1px solid rgba(214, 199, 182, 0.75);
    }

    .image-panel img {
      width: 100%;
      max-height: 360px;
      object-fit: contain;
      border-radius: 12px;
      background: #f8f4ed;
      border: 1px solid rgba(214, 199, 182, 0.75);
    }

    .image-panel .empty {
      display: grid;
      place-items: center;
      min-height: 220px;
      border-radius: 12px;
      border: 1px dashed var(--border);
      color: var(--muted);
      background: rgba(255, 253, 248, 0.66);
      font-size: 0.9rem;
    }

    .label {
      font-size: 0.76rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--muted);
    }

    .mono {
      font-family: var(--mono);
      font-size: 0.84rem;
      overflow-wrap: anywhere;
    }

    .url {
      color: var(--ok);
      text-decoration: none;
      overflow-wrap: anywhere;
    }

    pre {
      margin: 0;
      padding: 12px;
      border-radius: 12px;
      background: rgba(31, 26, 22, 0.05);
      color: var(--ink);
      font: 0.82rem/1.45 var(--mono);
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      max-height: 210px;
      overflow: auto;
    }

    .negative-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }

    .negative-card {
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px;
      background: rgba(255, 250, 242, 0.85);
    }

    .negative-card .pill {
      margin-right: 6px;
      margin-bottom: 8px;
    }

    .empty-state {
      display: grid;
      place-items: center;
      min-height: 50vh;
      text-align: center;
      color: var(--muted);
      padding: 20px;
    }

    .small {
      color: var(--muted);
      font-size: 0.84rem;
    }


    .mode-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 4px;
    }

    .mode-tab {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
      background: #fffaf2;
      color: var(--muted);
      cursor: pointer;
      font: inherit;
    }

    .mode-tab.active {
      border-color: rgba(175, 77, 38, 0.36);
      background: var(--accent-soft);
      color: var(--ink);
    }

    .graph-layout {
      display: grid;
      grid-template-columns: minmax(520px, 1.2fr) minmax(380px, 0.8fr);
      gap: 18px;
      margin-top: 22px;
      align-items: start;
    }

    .graph-layout.inspector-wide {
      grid-template-columns: minmax(420px, 0.75fr) minmax(560px, 1.25fr);
    }

    .graph-layout.inspector-hidden {
      grid-template-columns: minmax(0, 1fr);
    }

    .graph-layout.inspector-hidden .graph-inspector {
      display: none;
    }

    .graph-canvas, .graph-inspector {
      border: 1px solid var(--border);
      border-radius: 18px;
      background: rgba(255, 253, 248, 0.86);
      overflow: hidden;
    }

    .graph-canvas {
      height: min(72vh, 760px);
      min-height: 540px;
      overflow: hidden;
      position: sticky;
      top: 0;
      touch-action: none;
    }

    .graph-canvas svg {
      display: block;
      width: 100%;
      height: 100%;
      cursor: grab;
      user-select: none;
      background:
        linear-gradient(rgba(31, 26, 22, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(31, 26, 22, 0.035) 1px, transparent 1px);
      background-size: 28px 28px;
    }

    .graph-canvas svg.dragging {
      cursor: grabbing;
    }

    .graph-controls {
      position: absolute;
      right: 14px;
      top: 14px;
      z-index: 2;
      display: flex;
      gap: 6px;
      padding: 6px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: rgba(255, 253, 248, 0.92);
      box-shadow: var(--shadow);
    }

    .graph-button {
      min-width: 34px;
      height: 34px;
      padding: 0 8px;
      display: grid;
      place-items: center;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fffaf2;
      color: var(--ink);
      cursor: pointer;
      font: 700 16px var(--mono);
    }

    .graph-node, .graph-edge {
      cursor: pointer;
    }

    .graph-node rect {
      fill: #fffaf2;
      stroke: #9f8b77;
      stroke-width: 1.4;
    }

    .graph-node.gold rect {
      fill: #dff3e8;
      stroke: #1f8f5f;
      stroke-width: 2;
    }

    .graph-node.current rect {
      fill: #d8eaff;
      stroke: #2368d9;
      stroke-width: 3.4;
    }

    .graph-node.current .graph-text {
      fill: #144aa8;
      font-weight: 800;
    }

    .graph-node.negative rect {
      fill: #f7c8d0;
      stroke: #be3f55;
      stroke-width: 2.4;
    }

    .graph-node.context rect {
      fill: #eef4f6;
      stroke: #9bb0b8;
    }

    .graph-node.terminal rect {
      fill: #edf0f4;
    }

    .graph-node.selected rect {
      stroke: var(--accent);
      stroke-width: 3;
    }

    .graph-edge path {
      fill: none;
      stroke: #8b7a69;
      stroke-width: 1.8;
      marker-end: url(#arrow);
    }

    .graph-edge.gold path {
      stroke: #1f8f5f;
      stroke-width: 3.4;
      marker-end: url(#arrow-gold);
    }

    .graph-edge.current path {
      stroke-width: 4.6;
    }

    .graph-edge.negative path {
      stroke: #d75a6b;
      stroke-width: 2.8;
      marker-end: url(#arrow-negative);
    }

    .graph-edge.context path {
      stroke: #aebcc1;
      stroke-width: 1.5;
    }

    .graph-edge.self path {
      stroke-dasharray: 5 5;
    }

    .graph-edge.selected path {
      stroke: var(--accent);
      stroke-width: 3;
      marker-end: url(#arrow-selected);
    }

    .graph-text {
      font: 12px var(--mono);
      fill: var(--ink);
      pointer-events: none;
    }

    .graph-edge-label {
      font: 11px var(--mono);
      fill: var(--muted);
      pointer-events: none;
    }

    .graph-inspector {
      max-height: min(72vh, 760px);
      padding: 16px;
      display: grid;
      gap: 14px;
      align-content: start;
      overflow: auto;
    }

    .graph-inspector-toolbar {
      position: sticky;
      top: -16px;
      z-index: 3;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin: -16px -16px 0;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      background: rgba(255, 253, 248, 0.96);
      backdrop-filter: blur(8px);
    }

    .graph-inspector-toolbar .pill-row {
      flex-wrap: nowrap;
    }

    .inspector-button {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
      background: #fffaf2;
      color: var(--ink);
      cursor: pointer;
      font: 700 12px var(--mono);
      white-space: nowrap;
    }

    .inspector-button.active {
      border-color: rgba(175, 77, 38, 0.36);
      background: var(--accent-soft);
    }

    .step-strip {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 12px;
    }

    .step-button {
      min-width: 38px;
      height: 34px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #fffaf2;
      color: var(--ink);
      cursor: pointer;
      font: 700 13px var(--mono);
    }

    .step-button.active {
      background: #dff3e8;
      border-color: #1f8f5f;
    }

    .step-button:disabled {
      cursor: default;
      opacity: 0.45;
    }

    .step-summary {
      margin-top: 12px;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: rgba(255, 250, 242, 0.86);
    }

    .graph-legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }

    .legend-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      display: inline-block;
    }

    .state-preview {
      display: grid;
      grid-template-columns: 160px minmax(0, 1fr);
      gap: 14px;
      align-items: start;
    }

    .state-preview img {
      width: 100%;
      aspect-ratio: 16 / 10;
      object-fit: contain;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #f8f4ed;
    }

    .state-preview .empty {
      min-height: 100px;
      border-radius: 10px;
    }

    .state-preview-main {
      min-width: 0;
      display: grid;
      gap: 8px;
    }


    .screenshot-button {
      display: block;
      width: 100%;
      padding: 0;
      border: 0;
      background: transparent;
      cursor: zoom-in;
      text-align: left;
    }

    .screenshot-button:hover img {
      border-color: rgba(175, 77, 38, 0.56);
      box-shadow: 0 10px 24px rgba(79, 53, 31, 0.12);
    }

    .screenshot-frame {
      display: grid;
      gap: 8px;
    }

    .screenshot-frame img {
      width: 100%;
      max-height: 46vh;
      object-fit: contain;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #f8f4ed;
    }

    .screenshot-frame .empty {
      min-height: 180px;
    }

    .image-modal[hidden] {
      display: none;
    }

    .image-modal {
      position: fixed;
      inset: 0;
      z-index: 50;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      gap: 12px;
      padding: 18px;
      background: rgba(17, 13, 10, 0.9);
    }

    .image-modal-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      color: #fffaf2;
      font: 700 14px var(--mono);
    }

    .image-modal-close {
      border: 1px solid rgba(255, 250, 242, 0.38);
      border-radius: 999px;
      padding: 10px 14px;
      background: rgba(255, 250, 242, 0.12);
      color: #fffaf2;
      cursor: pointer;
      font: 700 14px var(--mono);
    }

    .image-modal-stage {
      min-height: 0;
      display: grid;
      place-items: center;
      overflow: auto;
    }

    .image-modal img {
      max-width: 96vw;
      max-height: 88vh;
      width: auto;
      height: auto;
      object-fit: contain;
      border-radius: 10px;
      background: #f8f4ed;
      box-shadow: 0 24px 90px rgba(0, 0, 0, 0.55);
    }

    .table {
      display: grid;
      gap: 8px;
    }

    .table-row {
      display: grid;
      grid-template-columns: 110px minmax(0, 1fr);
      gap: 10px;
      padding: 8px 0;
      border-bottom: 1px solid rgba(214, 199, 182, 0.7);
    }

    .table-row:last-child {
      border-bottom: 0;
    }

    @media (max-width: 1080px) {
      .shell {
        grid-template-columns: 1fr;
      }
      .sidebar {
        max-height: 44vh;
      }
      .graph-layout {
        grid-template-columns: 1fr;
      }
      .graph-layout.inspector-wide {
        grid-template-columns: 1fr;
      }
      .graph-canvas {
        position: relative;
        height: 58vh;
      }
      .graph-inspector {
        max-height: none;
      }
      .state-preview {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="panel sidebar">
      <div class="sidebar-head">
        <h1 class="title">Preference Trees</h1>
        <p class="subtitle" id="summary">Loading dataset index…</p>
      </div>
      <div class="filters">
        <label>
          Search goals
          <input id="search" type="search" placeholder="Type part of the trajectory goal">
        </label>
        <label>
          Domain
          <select id="domain"></select>
        </label>
        <div class="filter-grid">
          <label>
            Min gold states
            <input id="min-gold" type="number" min="0" step="1" placeholder="e.g. 5">
          </label>
          <label>
            Min local steps
            <input id="min-steps" type="number" min="0" step="1" placeholder="e.g. 4">
          </label>
          <label>
            Min step negatives
            <input id="min-negatives" type="number" min="0" step="1" placeholder="e.g. 2">
          </label>
          <label>
            Sample limit
            <select id="limit">
              <option value="250">250</option>
              <option value="500">500</option>
              <option value="1000">1000</option>
              <option value="0">All</option>
            </select>
          </label>
        </div>
        <label>
          Sort
          <select id="sort">
            <option value="default">Dataset order</option>
            <option value="gold_desc">Longest gold path</option>
            <option value="steps_desc">Most local steps</option>
            <option value="negatives_desc">Most step negatives</option>
            <option value="trajectories_desc">Most trajectories</option>
          </select>
        </label>
      </div>
      <div class="task-list" id="task-list"></div>
    </aside>

    <main class="panel detail">
      <div class="detail-head">
        <h1 class="title">Sample Inspector</h1>
        <p class="subtitle">Current state, gold next state, and mined negatives with screenshots.</p>
      </div>
      <div class="detail-body" id="detail"></div>
    </main>
  </div>

  <div class="image-modal" id="image-modal" hidden aria-hidden="true">
    <div class="image-modal-bar">
      <div id="image-modal-caption">Screenshot</div>
      <button class="image-modal-close" type="button" data-image-modal-close>Close</button>
    </div>
    <div class="image-modal-stage" data-image-modal-stage>
      <img id="image-modal-img" alt="">
    </div>
  </div>

  <script>
    const state = {
      tasks: [],
      domains: [],
      selectedId: null,
      query: "",
      domain: "",
      minGold: "",
      minSteps: "",
      minNegatives: "",
      sort: "default",
      limit: "250",
      currentTask: null,
      viewMode: "steps",
      selectedGraphNode: null,
      selectedGraphEdge: null,
      selectedStepIndex: 0,
      graphViewport: { x: 80, y: 120, scale: 0.95 },
      graphInspectorWide: false,
      graphInspectorHidden: false,
      metaMessage: "",
    };

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
    }

    function recordFormatLabel(format) {
      const labels = {
        preference_tree: "preference tree",
        grouped_sample: "grouped sample",
        pairwise_sample: "pairwise sample",
        pairwise_group: "pairwise group",
      };
      return labels[format] || format || "sample";
    }

    function pairCountLabel(count) {
      const value = Number(count || 0);
      return `${value} ${value === 1 ? "pair" : "pairs"}`;
    }

    function renderImage(url, alt) {
      if (!url) {
        return '<div class="empty">No screenshot saved</div>';
      }
      const safeUrl = escapeHtml(url);
      const safeAlt = escapeHtml(alt);
      return `
        <button class="screenshot-button" type="button" data-expand-image="${safeUrl}" data-expand-alt="${safeAlt}" title="Open full-size screenshot">
          <span class="screenshot-frame"><img src="${safeUrl}" alt="${safeAlt}" loading="lazy"></span>
        </button>
      `;
    }

    function openImageModal(url, alt) {
      const modal = document.getElementById("image-modal");
      const image = document.getElementById("image-modal-img");
      const caption = document.getElementById("image-modal-caption");
      if (!modal || !image || !url) return;
      image.src = url;
      image.alt = alt || "Expanded screenshot";
      if (caption) caption.textContent = alt || "Screenshot";
      modal.hidden = false;
      modal.setAttribute("aria-hidden", "false");
      document.body.style.overflow = "hidden";
    }

    function closeImageModal() {
      const modal = document.getElementById("image-modal");
      const image = document.getElementById("image-modal-img");
      if (!modal) return;
      modal.hidden = true;
      modal.setAttribute("aria-hidden", "true");
      if (image) image.removeAttribute("src");
      document.body.style.overflow = "";
    }

    function setupImageModal() {
      const modal = document.getElementById("image-modal");
      const stage = document.querySelector("[data-image-modal-stage]");
      const close = document.querySelector("[data-image-modal-close]");
      if (!modal || !stage || !close) return;
      close.addEventListener("click", closeImageModal);
      stage.addEventListener("click", (event) => {
        if (event.target === stage) closeImageModal();
      });
      document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && !modal.hidden) closeImageModal();
      });
    }

    function wireImageExpanders(root) {
      root.querySelectorAll("[data-expand-image]").forEach((button) => {
        button.addEventListener("click", (event) => {
          event.preventDefault();
          event.stopPropagation();
          openImageModal(button.dataset.expandImage, button.dataset.expandAlt);
        });
      });
    }

    function defaultStepIndex(task) {
      const steps = task.local_steps || [];
      const minNegatives = Number(state.minNegatives || 0);
      if (minNegatives > 0) {
        for (let index = steps.length - 1; index >= 0; index--) {
          if ((steps[index].negative_actions || []).length >= minNegatives) return index;
        }
      }
      return Math.max(0, steps.length - 1);
    }

    async function loadMeta() {
      const res = await fetch("/api/meta");
      const meta = await res.json();
      state.metaMessage = meta.message;
      document.getElementById("summary").textContent = meta.message;

      const domainSelect = document.getElementById("domain");
      domainSelect.innerHTML = '<option value="">All domains</option>' +
        meta.domains.map((entry) => (
          `<option value="${escapeHtml(entry.domain)}">${escapeHtml(entry.domain)} (${entry.count})</option>`
        )).join("");
    }

    async function loadTasks() {
      const params = new URLSearchParams();
      if (state.query) params.set("query", state.query);
      if (state.domain) params.set("domain", state.domain);
      if (state.minGold) params.set("min_gold", state.minGold);
      if (state.minSteps) params.set("min_steps", state.minSteps);
      if (state.minNegatives) params.set("min_negatives", state.minNegatives);
      if (state.sort && state.sort !== "default") params.set("sort", state.sort);
      params.set("limit", state.limit || "250");

      const res = await fetch(`/api/tasks?${params.toString()}`);
      const payload = await res.json();
      state.tasks = payload.tasks;
      const shown = state.tasks.length;
      const total = payload.total_matches ?? shown;
      const suffix = payload.message ? ` ${payload.message}` : "";
      document.getElementById("summary").textContent = `${shown} shown / ${total} matching.${suffix}`;

      if (!state.selectedId && state.tasks.length) {
        state.selectedId = state.tasks[0].id;
      } else if (state.selectedId && !state.tasks.some((task) => task.id === state.selectedId)) {
        state.selectedId = state.tasks[0]?.id ?? null;
      }

      renderTaskList();
      if (state.selectedId) {
        loadTask(state.selectedId);
      } else {
        renderEmpty(payload.message || "No samples matched the current filters.");
      }
    }

    function renderTaskList() {
      const container = document.getElementById("task-list");
      if (!state.tasks.length) {
        container.innerHTML = '<div class="empty-state"><div><h2>No samples</h2><p>Try a different search or regenerate the preference trees first.</p></div></div>';
        return;
      }

      container.innerHTML = state.tasks.map((task) => `
        <div class="task-row ${task.id === state.selectedId ? "active" : ""}" data-task-id="${task.id}">
          <h3>${escapeHtml(task.goal || "(missing goal)")}</h3>
          <div class="pill-row">
            <span class="pill">${escapeHtml(task.domain)}</span>
            ${task.record_format ? `<span class="pill">${escapeHtml(recordFormatLabel(task.record_format))}</span>` : ""}
            ${task.pairwise_pairs ? `<span class="pill">${escapeHtml(pairCountLabel(task.pairwise_pairs))}</span>` : ""}
            <span class="pill">${task.gold_path_length ?? 0} gold states</span>
            <span class="pill">${task.num_local_steps ?? 0} local steps</span>
            <span class="pill">${task.max_step_negatives ?? 0} max step negatives</span>
            <span class="pill">${task.total_neg_actions ?? 0} total negatives</span>
          </div>
          <div class="stats-row" style="margin-top: 8px;">
            <span class="small">${escapeHtml(task.file_name)} · line ${task.line_number} · ${task.num_trajectories ?? 0} trajectories</span>
            ${task.source_sample_id ? `<span class="small">source ${escapeHtml(task.source_sample_id)}</span>` : ""}
          </div>
        </div>
      `).join("");

      container.querySelectorAll(".task-row").forEach((node) => {
        node.addEventListener("click", () => {
          state.selectedId = node.dataset.taskId;
          renderTaskList();
          loadTask(state.selectedId);
        });
      });
    }

    function renderEmpty(message) {
      document.getElementById("detail").innerHTML = `
        <div class="empty-state">
          <div>
            <h2>Nothing selected</h2>
            <p>${escapeHtml(message)}</p>
          </div>
        </div>
      `;
    }

    async function loadTask(taskId) {
      const res = await fetch(`/api/task?id=${encodeURIComponent(taskId)}`);
      if (!res.ok) {
        renderEmpty("Failed to load task.");
        return;
      }
      const task = await res.json();
      state.currentTask = task;
      state.selectedGraphEdge = null;
      state.selectedStepIndex = defaultStepIndex(task);
      state.selectedGraphNode = currentGraphNodeKey(task);
      state.graphViewport = fitGraphViewport(task);
      renderTask(task);
    }


    function selectedStep(task) {
      const steps = task.local_steps || [];
      if (!steps.length) return null;
      const clamped = Math.min(Math.max(state.selectedStepIndex || 0, 0), steps.length - 1);
      state.selectedStepIndex = clamped;
      return steps[clamped];
    }

    function selectedNegativeStates(task) {
      const step = selectedStep(task);
      return new Set((step?.negative_actions || []).map((negative) => negative.next_state).filter(Boolean));
    }

    function selectedGoldIndex(task) {
      const step = selectedStep(task);
      const goldPath = task.gold_path || [];
      if (!goldPath.length) return 0;

      const stepIndex = Number(step?.step_index);
      if (Number.isInteger(stepIndex) && goldPath[stepIndex] === step?.state_id) return stepIndex;
      if (goldPath[state.selectedStepIndex] === step?.state_id) return state.selectedStepIndex;

      for (let index = 0; index < goldPath.length - 1; index++) {
        if (goldPath[index] === step?.state_id && goldPath[index + 1] === step?.gold_next_state) return index;
      }

      if (step?.state_id) {
        const pathIndex = goldPath.indexOf(step.state_id);
        if (pathIndex !== -1) return pathIndex;
      }

      const maxTransitionIndex = Math.max(0, goldPath.length - 2);
      return Math.min(Math.max(state.selectedStepIndex || 0, 0), maxTransitionIndex);
    }

    function visibleGoldEntries(task) {
      const step = selectedStep(task);
      const goldPath = task.gold_path || [];
      const currentGoldIndex = selectedGoldIndex(task);
      const entries = [];

      for (let index = 0; index <= currentGoldIndex && index < goldPath.length; index++) {
        entries.push({ index, nodeId: goldPath[index] });
      }

      const currentId = step?.state_id || goldPath[currentGoldIndex];
      if (currentId && !entries.some((entry) => entry.index === currentGoldIndex && entry.nodeId === currentId)) {
        entries.push({ index: currentGoldIndex, nodeId: currentId });
      }

      const nextId = step?.gold_next_state || goldPath[currentGoldIndex + 1];
      if (nextId) {
        entries.push({ index: currentGoldIndex + 1, nodeId: nextId });
      }

      const deduped = new Map();
      for (const entry of entries) {
        deduped.set(goldNodeKey(entry.index, entry.nodeId), entry);
      }
      return [...deduped.values()].sort((a, b) => a.index - b.index);
    }

    function goldNodeKey(index, nodeId) {
      return `gold:${index}:${nodeId}`;
    }

    function fallbackNodeKey(nodeId) {
      return `state:${nodeId || "unknown"}`;
    }

    function negativeNodeKey(index, nodeId) {
      return `negative:${state.selectedStepIndex}:${index}:${nodeId || "unknown"}`;
    }

    function rawNodeIdFromKey(nodeKey) {
      const text = String(nodeKey || "");
      const parts = text.split(":");
      return parts.length > 1 ? parts[parts.length - 1] : text;
    }

    function currentGraphNodeKey(task) {
      const step = selectedStep(task);
      const goldPath = task.gold_path || [];
      const currentId = step?.state_id || goldPath[0] || Object.keys(task.nodes || {})[0] || "";
      const currentGoldIndex = selectedGoldIndex(task);
      if (currentId && goldPath[currentGoldIndex] === currentId) return goldNodeKey(currentGoldIndex, currentId);
      return fallbackNodeKey(currentId);
    }

    function initialGraphNodeKey(task) {
      const goldPath = task.gold_path || [];
      if (goldPath[0]) return goldNodeKey(0, goldPath[0]);
      const firstNode = Object.keys(task.nodes || {})[0] || "";
      return firstNode ? fallbackNodeKey(firstNode) : null;
    }

    function graphNodeLabel(nodeEntry) {
      const nodeId = nodeEntry?.nodeId || "";
      const shortId = truncate(nodeId.replace(/^S_/, "S_"), 18);
      if (nodeEntry?.choiceLabel) return `${nodeEntry.choiceLabel} ${shortId}`;
      if (nodeEntry?.kind === "negative") return `neg ${shortId}`;
      if (nodeEntry?.goldIndex != null) return `T${nodeEntry.goldIndex} ${shortId}`;
      return shortId;
    }

    let graphYOffset = 0;

    function goldEdgeFor(task, fromNodeId, toNodeId, index) {
      const edges = task.gold_edges || task.edges || [];
      return edges.find((edge) => edge.from === fromNodeId && edge.to === toNodeId) || edges[index] || null;
    }

    function selectedStepEdges(task) {
      const step = selectedStep(task);
      const goldPath = task.gold_path || [];
      const edges = [];
      const currentGoldIndex = selectedGoldIndex(task);

      for (let index = 0; index < currentGoldIndex && index < goldPath.length - 1; index++) {
        const goldEdge = goldEdgeFor(task, goldPath[index], goldPath[index + 1], index);
        edges.push({
          from: goldNodeKey(index, goldPath[index]),
          to: goldNodeKey(index + 1, goldPath[index + 1]),
          fromNodeId: goldPath[index],
          toNodeId: goldPath[index + 1],
          action: goldEdge?.action || "",
          kind: "gold history",
          label: goldEdge?.action ? `gold ${index}` : `gold ${index}`,
        });
      }

      const currentId = step?.state_id || goldPath[currentGoldIndex];
      const nextId = step?.gold_next_state || goldPath[currentGoldIndex + 1];
      if (currentId && nextId) {
        edges.push({
          from: currentGraphNodeKey(task),
          to: goldNodeKey(currentGoldIndex + 1, nextId),
          fromNodeId: currentId,
          toNodeId: nextId,
          action: step?.gold_action || "",
          kind: "gold current",
          label: "gold choice",
          choiceLabel: "gold",
          candidateIndex: 0,
        });
      }

      if (step) {
        for (const [index, negative] of (step.negative_actions || []).entries()) {
          edges.push({
            from: currentGraphNodeKey(task),
            to: negativeNodeKey(index, negative.next_state),
            fromNodeId: step.state_id,
            toNodeId: negative.next_state,
            action: negative.action,
            kind: "negative",
            label: `neg ${index + 1}`,
            choiceLabel: `neg ${index + 1}`,
            candidateIndex: index + 1,
            negative,
          });
        }
      }

      return edges.filter((edge) => edge.from && edge.to);
    }

    function edgePath(edge, positions) {
      const source = positions.get(edge.from);
      const target = positions.get(edge.to);
      if (!source || !target) return "";

      if (edge.from === edge.to) {
        const loopY = source.y + graphYOffset - 74;
        return `M ${source.x + 118} ${source.y + graphYOffset - 6} C ${source.x + 185} ${loopY}, ${source.x - 45} ${loopY}, ${source.x + 22} ${source.y + graphYOffset - 6}`;
      }

      let startX;
      let startY = source.y + graphYOffset;
      let endX;
      let endY = target.y + graphYOffset;
      const dx = target.x - source.x;
      const dy = target.y - source.y;

      if (Math.abs(dx) < 8 && Math.abs(dy) > 20) {
        startX = source.x + 70;
        endX = target.x + 70;
        startY = source.y + graphYOffset + (dy > 0 ? 36 : -36);
        endY = target.y + graphYOffset + (dy > 0 ? -36 : 36);
      } else if (dx >= 0) {
        startX = source.x + 140;
        endX = target.x;
      } else {
        startX = source.x;
        endX = target.x + 140;
      }

      const bend = edge.kind === "negative" ? 82 : Math.abs(dy) > 20 ? 42 : 0;
      const midX = (startX + endX) / 2;
      const midY = (startY + endY) / 2 - bend;
      return `M ${startX} ${startY} Q ${midX} ${midY}, ${endX} ${endY}`;
    }

    function selectedGraphDetails(task) {
      const stepEdges = selectedStepEdges(task);
      if (state.selectedGraphEdge != null) {
        const edge = stepEdges[state.selectedGraphEdge];
        if (edge) {
          const sourceNode = (task.nodes || {})[edge.fromNodeId] || {};
          const targetNode = (task.nodes || {})[edge.toNodeId] || {};
          const meaning = edge.action
            ? actionMeaning(edge.action, sourceNode.obs_snippet || "")
            : { title: edge.label, detail: edge.label };
          const negative = edge.negative || null;
          return `
            <div>
              <div class="label">Selected transition</div>
              <div class="detail-card">
                <div class="pill-row">
                  <span class="pill">${escapeHtml(edge.kind || "edge")}</span>
                  ${edge.choiceLabel ? `<span class="pill">${escapeHtml(edge.choiceLabel)}</span>` : ""}
                  ${negative?.negative_source ? `<span class="pill">${escapeHtml(negative.negative_source)}</span>` : ""}
                </div>
                <div class="action">${escapeHtml(edge.action || edge.label || "")}</div>
                ${meaningHtml(meaning)}
                <div class="small">From: ${escapeHtml(edge.fromNodeId || edge.from)}</div>
                <div class="small">To: ${escapeHtml(edge.toNodeId || edge.to)}</div>
                ${targetNode.url ? `<a class="url" href="${escapeHtml(targetNode.url)}" target="_blank" rel="noreferrer">${escapeHtml(targetNode.url)}</a>` : ""}
                ${negative?.reason ? `<div class="small">${escapeHtml(negative.reason)}</div>` : ""}
              </div>
            </div>
          `;
        }
      }

      const nodeKey = state.selectedGraphNode;
      if (!nodeKey) {
        return `
          <div>
            <div class="label">Selection</div>
            <div class="small">Click a node or transition to inspect it.</div>
          </div>
        `;
      }

      const layout = graphLayout(task);
      const nodeEntry = layout.nodes.find((candidate) => candidate.key === nodeKey);
      const nodeId = nodeEntry?.nodeId || rawNodeIdFromKey(nodeKey);
      const node = (task.nodes || {})[nodeId] || {};
      const step = selectedStep(task);
      const negative = (step?.negative_actions || []).find((candidate, index) => negativeNodeKey(index, candidate.next_state) === nodeKey);
      const imageUrl = node.screenshot_url || negative?.next_screenshot_url || "";
      const obs = node.obs_snippet || negative?.next_obs || "";
      const url = node.url || negative?.next_url || "";
      const kind = nodeEntry?.kind || "state";
      return `
        <div>
          <div class="label">Selected state</div>
          <div class="detail-card">
            <div class="pill-row">
              <span class="pill">${escapeHtml(kind)}</span>
              ${nodeEntry?.choiceLabel ? `<span class="pill">${escapeHtml(nodeEntry.choiceLabel)}</span>` : ""}
              ${nodeEntry?.goldIndex != null ? `<span class="pill">T${nodeEntry.goldIndex}</span>` : ""}
              <span class="pill">${escapeHtml(nodeId)}</span>
            </div>
            ${renderImage(imageUrl, "Selected graph state screenshot")}
            ${url ? `<a class="url" href="${escapeHtml(url)}" target="_blank" rel="noreferrer">${escapeHtml(url)}</a>` : '<div class="small">No URL saved for this state.</div>'}
            <pre>${escapeHtml(obs || "No accessibility-tree snippet saved for this state.")}</pre>
          </div>
        </div>
      `;
    }

    function truncate(value, maxLength = 42) {
      const text = String(value ?? "");
      return text.length > maxLength ? `${text.slice(0, maxLength - 3)}...` : text;
    }

    function escapeRegex(value) {
      return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    function actionTargetId(action) {
      const match = String(action || "").match(/^[a-zA-Z_]+\((?:'|")?([^'"),]+)(?:'|")?/);
      if (!match) return "";
      return String(match[1]).replace(/\\+$/, "").trim();
    }

    function actionName(action) {
      const match = String(action || "").match(/^([a-zA-Z_]+)\s*(?:\(|$)/);
      return match ? match[1] : String(action || "").trim();
    }

    function findAxtreeElement(obs, elementId) {
      if (!obs || !elementId) return null;
      const regex = new RegExp(`^\\s*\\[${escapeRegex(elementId)}\\]\\s+(.+)$`, "m");
      const match = String(obs).match(regex);
      if (!match) return null;
      const line = match[1].trim();
      const roleMatch = line.match(/^([^'\s]+)\s+'([^']*)'(.*)$/);
      if (!roleMatch) return { line, role: "element", name: "", rest: "" };
      return {
        line,
        role: roleMatch[1],
        name: roleMatch[2],
        rest: roleMatch[3].trim(),
      };
    }

    function gotoUrl(action) {
      const match = String(action || "").match(/goto\((?:'|")(.+?)(?:'|")\)/);
      return match ? match[1] : "";
    }

    function actionMeaning(action, obs) {
      const raw = String(action || "").trim();
      if (!raw) return { short: "missing action", title: "No action saved", detail: "No action saved for this edge." };
      const name = actionName(raw);
      if (name === "noop" || raw === "noop()") {
        return {
          short: "noop",
          title: "No operation",
          detail: "No operation: the agent did not request a browser change.",
        };
      }
      if (name === "goto") {
        const url = gotoUrl(raw);
        return {
          short: `goto ${truncate(url, 28)}`,
          title: `Navigate directly to ${url || "a URL"}`,
          detail: `Navigate directly to ${url || "a URL"}.`,
        };
      }

      const targetId = actionTargetId(raw);
      const element = findAxtreeElement(obs, targetId);
      const verb = name === "click" ? "Click" : name === "fill" ? "Fill" : name === "select_option" ? "Select" : name;
      if (element) {
        const namePart = element.name ? `${element.role} '${element.name}'` : element.role;
        const rest = element.rest ? ` (${truncate(element.rest, 80)})` : "";
        return {
          short: `${name} ${truncate(element.name || `[${targetId}]`, 24)}`,
          title: `${verb} [${targetId}]: ${element.line}`,
          detail: `${verb} accessibility node [${targetId}]: ${namePart}${rest}.`,
        };
      }

      if (targetId) {
        return {
          short: `${name} [${targetId}]`,
          title: `${verb} accessibility node [${targetId}]`,
          detail: `${verb} accessibility node [${targetId}]. The stored observation snippet does not include this node, so the label is unavailable here.`,
        };
      }

      return {
        short: truncate(raw, 34),
        title: raw,
        detail: raw,
      };
    }

    function meaningHtml(meaning) {
      return `<div class="action-meaning"><strong>Meaning:</strong> ${escapeHtml(meaning.detail)}</div>`;
    }

    function graphLayout(task) {
      const step = selectedStep(task);
      const goldPath = task.gold_path || [];
      const currentId = step?.state_id || goldPath[0] || Object.keys(task.nodes || {})[0];
      const currentGoldIndex = selectedGoldIndex(task);
      const currentKey = currentGraphNodeKey(task);
      const positions = new Map();
      const nodeMap = new Map();
      const xGap = 300;
      const rowGap = 245;
      const nodesPerRow = 7;
      const marginX = 90;
      const baseY = 210;
      const visibleGold = visibleGoldEntries(task);

      function addNode(entry) {
        if (!entry.key || nodeMap.has(entry.key)) return;
        nodeMap.set(entry.key, entry);
      }

      function goldPosition(displayIndex) {
        const row = Math.floor(displayIndex / nodesPerRow);
        const offset = displayIndex % nodesPerRow;
        const col = row % 2 === 0 ? offset : nodesPerRow - 1 - offset;
        return { x: marginX + col * xGap, y: baseY + row * rowGap };
      }

      visibleGold.forEach((entry, displayIndex) => {
        const key = goldNodeKey(entry.index, entry.nodeId);
        const isGoldChoice = step && entry.index === currentGoldIndex + 1 && entry.nodeId === step.gold_next_state;
        positions.set(key, goldPosition(displayIndex));
        addNode({
          key,
          nodeId: entry.nodeId,
          kind: key === currentKey ? "current" : "gold",
          goldIndex: entry.index,
          choiceLabel: isGoldChoice ? "gold" : "",
          candidateIndex: isGoldChoice ? 0 : null,
        });
      });

      if (currentId && !positions.has(currentKey)) {
        positions.set(currentKey, goldPosition(Math.max(0, visibleGold.length - 2)));
        addNode({ key: currentKey, nodeId: currentId, kind: "current" });
      }

      const currentPos = positions.get(currentKey) || goldPosition(Math.max(0, visibleGold.length - 2));
      const nextId = step?.gold_next_state || goldPath[currentGoldIndex + 1];
      const nextKey = nextId ? goldNodeKey(currentGoldIndex + 1, nextId) : "";
      const nextPos = positions.get(nextKey);
      const maxGoldX = marginX + (nodesPerRow - 1) * xGap;
      let branchDir = 1;
      if (nextPos && Math.abs(nextPos.x - currentPos.x) >= 8) branchDir = nextPos.x > currentPos.x ? 1 : -1;
      if (nextPos && Math.abs(nextPos.x - currentPos.x) < 8) branchDir = currentPos.x < marginX + (maxGoldX - marginX) / 2 ? 1 : -1;
      let candidateX = currentPos.x + branchDir * xGap;
      if (candidateX < marginX || candidateX > maxGoldX) candidateX = currentPos.x - branchDir * xGap;

      const negGap = 155;
      const negatives = step?.negative_actions || [];
      const startY = currentPos.y - ((negatives.length - 1) * negGap) / 2;
      negatives.forEach((negative, index) => {
        if (!negative.next_state) return;
        const key = negativeNodeKey(index, negative.next_state);
        const targetY = startY + index * negGap;
        positions.set(key, { x: candidateX, y: Math.abs(targetY - currentPos.y) < 4 ? targetY + 125 : targetY });
        addNode({
          key,
          nodeId: negative.next_state,
          kind: "negative",
          negativeIndex: index,
          choiceLabel: `neg ${index + 1}`,
          candidateIndex: index + 1,
        });
      });

      const maxX = Math.max(720, ...[...positions.values()].map((pos) => pos.x + 240));
      const minY = Math.min(80, ...[...positions.values()].map((pos) => pos.y - 100));
      const maxY = Math.max(460, ...[...positions.values()].map((pos) => pos.y + 100));
      return {
        positions,
        nodes: [...nodeMap.values()],
        width: maxX + 100,
        height: maxY - minY + 100,
        yOffset: minY < 0 ? -minY + 40 : 0,
      };
    }

    function fitGraphViewport(task) {
      const { width, height } = graphLayout(task);
      const scale = Math.min(0.95, Math.max(0.12, Math.min(860 / width, 560 / height)));
      return {
        x: 60,
        y: Math.max(36, (680 - height * scale) / 2),
        scale,
      };
    }

    function graphTransform() {
      const viewport = state.graphViewport;
      return `translate(${viewport.x} ${viewport.y}) scale(${viewport.scale})`;
    }

    function zoomGraphAt(container, delta, clientX, clientY) {
      const rect = container.getBoundingClientRect();
      const viewport = state.graphViewport;
      const oldScale = viewport.scale;
      const nextScale = Math.min(3, Math.max(0.12, oldScale * delta));
      const localX = clientX - rect.left;
      const localY = clientY - rect.top;
      const graphX = (localX - viewport.x) / oldScale;
      const graphY = (localY - viewport.y) / oldScale;
      state.graphViewport = {
        x: localX - graphX * nextScale,
        y: localY - graphY * nextScale,
        scale: nextScale,
      };
      renderTask(state.currentTask);
    }

    function renderGraph(task) {
      const step = selectedStep(task);
      const { positions, nodes, width, height, yOffset } = graphLayout(task);
      graphYOffset = yOffset;
      const currentNode = step?.state_id;
      const goldNext = step?.gold_next_state;
      const selectedEdges = selectedStepEdges(task);

      const edgeHtml = selectedEdges.map((edge, index) => {
        const source = positions.get(edge.from);
        const target = positions.get(edge.to);
        if (!source || !target) return "";
        const selected = state.selectedGraphEdge === index ? "selected" : "";
        const gold = edge.kind.includes("gold") ? "gold" : "";
        const negative = edge.kind === "negative" ? "negative" : "";
        const context = edge.kind.includes("context") ? "context" : "";
        const current = edge.kind.includes("current") ? "current" : "";
        const sourceNode = (task.nodes || {})[edge.fromNodeId] || {};
        const meaning = edge.action ? actionMeaning(edge.action, sourceNode.obs_snippet || "") : { short: edge.label, title: edge.label, detail: edge.label };
        const path = edgePath(edge, positions);
        const labelX = (source.x + target.x) / 2 + (edge.kind === "negative" ? 36 : 12);
        const labelY = (source.y + target.y) / 2 - (edge.kind === "negative" ? 34 : 18) + yOffset;
        return `
          <g class="graph-edge ${gold} ${negative} ${context} ${current} ${selected}" data-step-edge-index="${index}">
            <title>${escapeHtml(meaning.title)}</title>
            <path d="${path}"></path>
            ${edge.action || edge.kind.includes("current") || edge.kind === "negative" ? `<text class="graph-edge-label" x="${labelX}" y="${labelY}">${escapeHtml(truncate(meaning.short, 30))}</text>` : ""}
          </g>
        `;
      }).join("");

      const nodeHtml = nodes.map((nodeEntry) => {
        const node = (task.nodes || {})[nodeEntry.nodeId] || {};
        const pos = positions.get(nodeEntry.key);
        if (!pos) return "";
        const kind = nodeEntry.kind;
        const selected = state.selectedGraphNode === nodeEntry.key && state.selectedGraphEdge == null ? "selected" : "";
        const title = truncate((node.url || "").replace(/^https?:\/\//, ""), 30);
        const occurrence = nodeEntry.goldIndex != null ? `T${nodeEntry.goldIndex}: ` : "";
        return `
          <g class="graph-node ${kind} ${selected}" data-node-key="${escapeHtml(nodeEntry.key)}" data-node-id="${escapeHtml(nodeEntry.nodeId)}" transform="translate(${pos.x}, ${pos.y + yOffset - 34})">
            <title>${escapeHtml(occurrence + nodeEntry.nodeId)}\n${escapeHtml(node.url || "")}</title>
            <rect width="140" height="68" rx="8"></rect>
            <text class="graph-text" x="12" y="24">${escapeHtml(graphNodeLabel(nodeEntry))}</text>
            <text class="graph-edge-label" x="12" y="47">${escapeHtml(title)}</text>
          </g>
        `;
      }).join("");

      const stepButtons = (task.local_steps || []).map((candidate, index) => `
        <button class="step-button ${index === state.selectedStepIndex ? "active" : ""}" data-step-index="${index}" type="button">${index}</button>
      `).join("");
      const currentMeaning = step ? actionMeaning(step.gold_action, ((task.nodes || {})[step.state_id] || {}).obs_snippet || "") : null;
      const candidateCount = (step?.negative_actions || []).length + (step?.gold_next_state ? 1 : 0);
      const graphLayoutClass = [
        "graph-layout",
        state.graphInspectorWide ? "inspector-wide" : "",
        state.graphInspectorHidden ? "inspector-hidden" : "",
      ].filter(Boolean).join(" ");
      const candidateRows = (() => {
        if (!step) return "";
        const sourceObs = ((task.nodes || {})[step.state_id] || {}).obs_snippet || "";
        const goldMeaning = actionMeaning(step.gold_action, sourceObs);
        const rows = [];
        if (step.gold_next_state) {
          rows.push(`
            <div class="table-row">
              <span class="small">gold</span>
              <span>
                <span class="mono">${escapeHtml(goldMeaning.short)}</span>
                <span class="small"> -> ${escapeHtml(step.gold_next_state || "")} (gold)</span>
              </span>
            </div>
          `);
        }
        for (const [index, negative] of (step.negative_actions || []).entries()) {
          const meaning = actionMeaning(negative.action, sourceObs);
          rows.push(`
            <div class="table-row">
              <span class="small">neg ${index + 1}</span>
              <span>
                <span class="mono">${escapeHtml(meaning.short)}</span>
                <span class="small"> -> ${escapeHtml(negative.next_state || "")} (${escapeHtml(negative.negative_source || negative.negative_type || "negative")})</span>
                ${negative.pair_id ? `<span class="small"> ${escapeHtml(negative.pair_id)}</span>` : ""}
              </span>
            </div>
          `);
        }
        return rows.join("");
      })();

      return `
        <section class="${graphLayoutClass}">
          <div class="graph-canvas" data-graph-canvas>
            <div class="graph-controls">
              <button class="graph-button" data-graph-zoom="in" type="button" title="Zoom in">+</button>
              <button class="graph-button" data-graph-zoom="out" type="button" title="Zoom out">-</button>
              <button class="graph-button" data-graph-zoom="reset" type="button" title="Fit visible graph">fit</button>
              <button class="graph-button" data-inspector-toggle="hidden" type="button" title="${state.graphInspectorHidden ? "Show right inspector" : "Hide right inspector"}">${state.graphInspectorHidden ? "show panel" : "hide panel"}</button>
            </div>
            <svg viewBox="0 0 980 680" role="img" aria-label="Step candidate graph" data-graph-svg>
              <defs>
                <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
                  <path d="M0,0 L0,6 L9,3 z" fill="#8b7a69"></path>
                </marker>
                <marker id="arrow-gold" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
                  <path d="M0,0 L0,6 L9,3 z" fill="#1f8f5f"></path>
                </marker>
                <marker id="arrow-negative" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
                  <path d="M0,0 L0,6 L9,3 z" fill="#d75a6b"></path>
                </marker>
                <marker id="arrow-selected" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
                  <path d="M0,0 L0,6 L9,3 z" fill="#af4d26"></path>
                </marker>
              </defs>
              <g transform="${graphTransform()}">
                ${edgeHtml}
                ${nodeHtml}
              </g>
            </svg>
          </div>
          <aside class="graph-inspector">
            <div class="graph-inspector-toolbar">
              <div class="label">Inspector</div>
              <div class="pill-row">
                <button class="inspector-button ${state.graphInspectorWide ? "active" : ""}" data-inspector-toggle="wide" type="button">${state.graphInspectorWide ? "Normal width" : "Wide inspector"}</button>
                <button class="inspector-button" data-inspector-toggle="hidden" type="button">Hide inspector</button>
              </div>
            </div>
            <div>
              <div class="label">Step</div>
              <div class="step-strip">${stepButtons || '<span class="small">No local steps</span>'}</div>
              <div class="step-summary">
                <div class="mono">T = ${step?.step_index ?? "n/a"}</div>
                <div class="small">Current state: ${escapeHtml(currentNode || "")}</div>
                <div class="small">Showing gold history T0..T plus the current sample's candidate choices for T+1.</div>
                <div class="small">Candidate choices for T+1: ${candidateCount} (${(step?.negative_actions || []).length} negatives + gold)</div>
                ${currentMeaning ? meaningHtml(currentMeaning) : ""}
              </div>
            </div>
            <div>
              <div class="label">Graph legend</div>
              <div class="graph-legend">
                <span class="pill"><span class="legend-dot" style="background: #1f8f5f;"></span>gold history + gold choice</span>
                <span class="pill"><span class="legend-dot" style="background: #d75a6b;"></span>negative choices</span>
                <span class="pill"><span class="legend-dot" style="background: #2368d9;"></span>current step</span>
              </div>
            </div>
            ${selectedGraphDetails(task)}
            <div>
              <div class="label">Current-step candidate choices</div>
              <div class="table">${candidateRows || '<div class="small">No candidate choices for this selected step.</div>'}</div>
            </div>
          </aside>
        </section>
      `;
    }

    function renderTask(task) {
      const detail = document.getElementById("detail");
      const stats = task.dataset_stats || {};

      const stepsHtml = (task.local_steps || []).map((step) => {
        const goldMeaning = actionMeaning(step.gold_action, step.current_obs || "");
        return `
        <section class="step-card">
          <div class="step-head">
            <h3>Step ${step.step_index}</h3>
            <div class="pill-row">
              <span class="pill">${step.num_negatives} negatives</span>
              ${step.zero_neg_reason ? `<span class="pill">${escapeHtml(step.zero_neg_reason)}</span>` : ""}
            </div>
          </div>

          <div class="label">Gold action</div>
          <div class="action">${escapeHtml(step.gold_action || "(missing)")}</div>
          ${meaningHtml(goldMeaning)}

          <div class="image-grid">
            <div class="image-panel">
              <div class="label">Current state</div>
              ${renderImage(step.current_screenshot_url, "Current state screenshot")}
              <div class="mono">${escapeHtml(step.state_id)}</div>
              ${step.current_url ? `<a class="url" href="${escapeHtml(step.current_url)}" target="_blank" rel="noreferrer">${escapeHtml(step.current_url)}</a>` : '<div class="small">No URL saved</div>'}
              <pre>${escapeHtml(step.current_obs || "")}</pre>
            </div>
            <div class="image-panel">
              <div class="label">Gold next state</div>
              ${renderImage(step.gold_next_screenshot_url, "Gold next screenshot")}
              <div class="mono">${escapeHtml(step.gold_next_state)}</div>
              ${step.gold_next_url ? `<a class="url" href="${escapeHtml(step.gold_next_url)}" target="_blank" rel="noreferrer">${escapeHtml(step.gold_next_url)}</a>` : '<div class="small">No URL saved</div>'}
              <pre>${escapeHtml(step.gold_next_obs || "")}</pre>
            </div>
          </div>

          <div style="margin-top: 16px;" class="label">Negative actions</div>
          <div class="negative-grid">
            ${(step.negative_actions || []).map((neg) => {
              const negMeaning = actionMeaning(neg.action, step.current_obs || "");
              return `
              <article class="negative-card">
                <div class="pill-row">
                  <span class="pill">${escapeHtml(neg.negative_type || "unknown")}</span>
                  ${neg.negative_source ? `<span class="pill">${escapeHtml(neg.negative_source)}</span>` : ""}
                  ${neg.pair_id ? `<span class="pill">${escapeHtml(neg.pair_id)}</span>` : ""}
                  ${neg.detour_length != null ? `<span class="pill">+${escapeHtml(neg.detour_length)} steps</span>` : ""}
                </div>
                <div class="action">${escapeHtml(neg.action || "(missing)")}</div>
                ${meaningHtml(negMeaning)}
                <div class="small" style="margin-top: 10px;">${escapeHtml(neg.reason || "")}</div>
                <div class="image-panel" style="margin-top: 12px;">
                  ${renderImage(neg.next_screenshot_url, "Negative next screenshot")}
                  <div class="mono">${escapeHtml(neg.next_state || "")}</div>
                  ${neg.next_url ? `<a class="url" href="${escapeHtml(neg.next_url)}" target="_blank" rel="noreferrer">${escapeHtml(neg.next_url)}</a>` : '<div class="small">No URL saved</div>'}
                  <pre>${escapeHtml(neg.next_obs || "")}</pre>
                </div>
              </article>
            `;
            }).join("") || '<div class="small">No negatives saved for this step.</div>'}
          </div>
        </section>
      `;
      }).join("");

      detail.innerHTML = `
        <section class="hero">
          <h2>${escapeHtml(task.goal || "(missing goal)")}</h2>
          <div class="hero-meta">
            <span class="pill">${escapeHtml(task.domain || "unknown")}</span>
            <span class="pill">${escapeHtml(task.file_name || "")}</span>
            ${task.record_format ? `<span class="pill">${escapeHtml(recordFormatLabel(task.record_format))}</span>` : ""}
            ${task.pairwise_pairs ? `<span class="pill">${escapeHtml(pairCountLabel(task.pairwise_pairs))}</span>` : ""}
            ${task.source_sample_id ? `<span class="pill">source ${escapeHtml(task.source_sample_id)}</span>` : ""}
            ${task.pair_id ? `<span class="pill">${escapeHtml(task.pair_id)}</span>` : ""}
          </div>
          <div class="stats-row">
            <div class="stat-card"><strong>${task.num_states ?? 0}</strong><span>states</span></div>
            <div class="stat-card"><strong>${task.num_edges ?? 0}</strong><span>edges</span></div>
            <div class="stat-card"><strong>${task.num_trajectories ?? 0}</strong><span>trajectories</span></div>
            <div class="stat-card"><strong>${stats.total_neg_actions ?? 0}</strong><span>negative actions</span></div>
          </div>
          <div class="small">Gold path: ${escapeHtml((task.gold_path || []).join(" → "))}</div>
          <div class="mode-tabs" role="tablist">
            <button class="mode-tab ${state.viewMode === "steps" ? "active" : ""}" data-view-mode="steps" type="button">Step view</button>
            <button class="mode-tab ${state.viewMode === "graph" ? "active" : ""}" data-view-mode="graph" type="button">Graph view</button>
          </div>
        </section>
        ${state.viewMode === "graph" ? renderGraph(task) : (stepsHtml || '<div class="empty-state"><div><h2>No local steps</h2><p>This task did not produce training steps.</p></div></div>')}
      `;

      wireImageExpanders(detail);

      detail.querySelectorAll("[data-inspector-toggle]").forEach((button) => {
        button.addEventListener("click", () => {
          const mode = button.dataset.inspectorToggle;
          if (mode === "wide") state.graphInspectorWide = !state.graphInspectorWide;
          if (mode === "hidden") state.graphInspectorHidden = !state.graphInspectorHidden;
          renderTask(state.currentTask);
        });
      });

      detail.querySelectorAll("[data-view-mode]").forEach((button) => {
        button.addEventListener("click", () => {
          state.viewMode = button.dataset.viewMode;
          renderTask(state.currentTask);
        });
      });

      detail.querySelectorAll("[data-node-key]").forEach((node) => {
        node.addEventListener("click", () => {
          state.selectedGraphNode = node.dataset.nodeKey;
          state.selectedGraphEdge = null;
          renderTask(state.currentTask);
        });
      });

      detail.querySelectorAll("[data-step-edge-index]").forEach((edge) => {
        edge.addEventListener("click", () => {
          state.selectedGraphEdge = Number(edge.dataset.stepEdgeIndex);
          renderTask(state.currentTask);
        });
      });

      detail.querySelectorAll("[data-step-index]").forEach((button) => {
        button.addEventListener("click", () => {
          state.selectedStepIndex = Number(button.dataset.stepIndex);
          const step = selectedStep(state.currentTask);
          state.selectedGraphNode = currentGraphNodeKey(state.currentTask);
          state.selectedGraphEdge = null;
          renderTask(state.currentTask);
        });
      });

      const graphCanvas = detail.querySelector("[data-graph-canvas]");
      const graphSvg = detail.querySelector("[data-graph-svg]");
      if (graphCanvas && graphSvg) {
        let dragging = false;
        let lastX = 0;
        let lastY = 0;

        graphSvg.addEventListener("wheel", (event) => {
          event.preventDefault();
          zoomGraphAt(graphCanvas, event.deltaY < 0 ? 1.12 : 0.89, event.clientX, event.clientY);
        }, { passive: false });

        graphSvg.addEventListener("pointerdown", (event) => {
          if (event.target.closest(".graph-node") || event.target.closest(".graph-edge")) return;
          dragging = true;
          lastX = event.clientX;
          lastY = event.clientY;
          graphSvg.classList.add("dragging");
          graphSvg.setPointerCapture(event.pointerId);
        });

        graphSvg.addEventListener("pointermove", (event) => {
          if (!dragging) return;
          state.graphViewport.x += event.clientX - lastX;
          state.graphViewport.y += event.clientY - lastY;
          lastX = event.clientX;
          lastY = event.clientY;
          const group = graphSvg.querySelector("g[transform]");
          if (group) group.setAttribute("transform", graphTransform());
        });

        graphSvg.addEventListener("pointerup", (event) => {
          dragging = false;
          graphSvg.classList.remove("dragging");
          if (graphSvg.hasPointerCapture(event.pointerId)) graphSvg.releasePointerCapture(event.pointerId);
        });

        graphSvg.addEventListener("pointercancel", () => {
          dragging = false;
          graphSvg.classList.remove("dragging");
        });

        detail.querySelectorAll("[data-graph-zoom]").forEach((button) => {
          button.addEventListener("click", () => {
            const mode = button.dataset.graphZoom;
            if (mode === "reset") {
              state.graphViewport = fitGraphViewport(state.currentTask);
              renderTask(state.currentTask);
              return;
            }
            const rect = graphCanvas.getBoundingClientRect();
            zoomGraphAt(graphCanvas, mode === "in" ? 1.18 : 0.85, rect.left + rect.width / 2, rect.top + rect.height / 2);
          });
        });
      }
    }

    function refreshTaskFilters() {
      state.selectedId = null;
      loadTasks();
    }

    setupImageModal();

    document.getElementById("search").addEventListener("input", (event) => {
      state.query = event.target.value.trim();
      refreshTaskFilters();
    });

    document.getElementById("domain").addEventListener("change", (event) => {
      state.domain = event.target.value;
      refreshTaskFilters();
    });

    document.getElementById("min-gold").addEventListener("input", (event) => {
      state.minGold = event.target.value;
      refreshTaskFilters();
    });

    document.getElementById("min-steps").addEventListener("input", (event) => {
      state.minSteps = event.target.value;
      refreshTaskFilters();
    });

    document.getElementById("min-negatives").addEventListener("input", (event) => {
      state.minNegatives = event.target.value;
      refreshTaskFilters();
    });

    document.getElementById("sort").addEventListener("change", (event) => {
      state.sort = event.target.value;
      refreshTaskFilters();
    });

    document.getElementById("limit").addEventListener("change", (event) => {
      state.limit = event.target.value;
      refreshTaskFilters();
    });

    loadMeta().then(loadTasks).catch((error) => {
      console.error(error);
      renderEmpty("Failed to load the viewer index.");
    });
  </script>
</body>
</html>
"""


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _json_string_value(line: str, key: str, default: str = "") -> str:
    marker = f'"{key}":'
    start = line.find(marker)
    if start == -1:
        return default
    start = line.find('"', start + len(marker))
    if start == -1:
        return default
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(line[start:])
    except json.JSONDecodeError:
        return default
    return value if isinstance(value, str) else default


def _json_int_value(line: str, key: str, default: int = 0) -> int:
    marker = f'"{key}":'
    start = line.find(marker)
    if start == -1:
        return default
    start += len(marker)
    while start < len(line) and line[start].isspace():
        start += 1
    end = start
    while end < len(line) and line[end].isdigit():
        end += 1
    try:
        return int(line[start:end])
    except ValueError:
        return default


def _json_array_len(line: str, key: str) -> int:
    marker = f'"{key}":'
    start = line.find(marker)
    if start == -1:
        return 0
    i = start + len(marker)
    while i < len(line) and line[i].isspace():
        i += 1
    if i >= len(line) or line[i] != '[':
        return 0
    i += 1
    depth = 1
    in_string = False
    escaped = False
    count = 0
    seen_value = False
    while i < len(line):
        char = line[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
                seen_value = True
            elif char == '[':
                depth += 1
                seen_value = True
            elif char == '{':
                depth += 1
                seen_value = True
            elif char == ']' or char == '}':
                depth -= 1
                if depth == 0:
                    return count + 1 if seen_value else 0
            elif char == ',' and depth == 1:
                count += 1
            elif not char.isspace():
                seen_value = True
        i += 1
    return 0


def _json_nested_int(line: str, parent_key: str, child_key: str, default: int = 0) -> int:
    parent = line.find(f'"{parent_key}":')
    if parent == -1:
        return default
    child = line.find(f'"{child_key}":', parent)
    if child == -1:
        return default
    return _json_int_value(line[child:], child_key, default)


def _json_int_values(line: str, key: str) -> List[int]:
    marker = f'"{key}":'
    values: List[int] = []
    start = 0
    while True:
        found = line.find(marker, start)
        if found == -1:
            return values
        cursor = found + len(marker)
        while cursor < len(line) and line[cursor].isspace():
            cursor += 1
        end = cursor
        while end < len(line) and line[end].isdigit():
            end += 1
        try:
            values.append(int(line[cursor:end]))
        except ValueError:
            pass
        start = end


def _parse_int(value: str, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


class PreferenceTreeStore:
    """File-offset index over preference tree and grouped graph JSONL files."""

    def __init__(
        self,
        input_dir: str,
        dataset_root: str,
        max_index_tasks: int = 0,
        group_pairwise: bool = False,
    ):
        self.input_dir = Path(input_dir).expanduser().resolve()
        self.input_base_dir = self.input_dir if self.input_dir.is_dir() else self.input_dir.parent
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.max_index_tasks = max_index_tasks
        self.group_pairwise = group_pairwise
        self.allowed_roots = [self.input_base_dir, self.dataset_root]
        self.records: List[Dict] = []
        self._record_map: Dict[str, Dict] = {}
        self._build_index()

    def _jsonl_files(self) -> List[Path]:
        if self.input_dir.is_file():
            return [self.input_dir] if self.input_dir.suffix == ".jsonl" else []
        if self.input_dir.is_dir():
            return sorted(self.input_dir.glob("*.jsonl"))
        return []

    def _build_index(self) -> None:
        if not self.input_dir.exists():
            return

        for file_path in self._jsonl_files():
            inferred_domain = file_path.stem.replace("_preference_trees", "")
            with file_path.open("r", encoding="utf-8") as handle:
                line_number = 0
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break

                    line_number += 1
                    if not line.strip():
                        continue

                    task_id = f"{file_path.name}:{offset}"
                    step_negative_counts = _json_int_values(line, "num_negatives")
                    if self.group_pairwise and self._line_looks_pairwise(line):
                        pairwise_sample = json.loads(line)
                        self._add_pairwise_group_summary(
                            pairwise_sample,
                            file_path,
                            line_number,
                            offset,
                            inferred_domain,
                        )
                        continue
                    if self._line_looks_grouped_sample(line):
                        grouped_sample = json.loads(line)
                        summary = self._grouped_sample_summary(
                            grouped_sample,
                            task_id,
                            file_path,
                            line_number,
                            offset,
                            inferred_domain,
                        )
                    else:
                        summary = {
                            "id": task_id,
                            "domain": _json_string_value(line, "domain", inferred_domain),
                            "goal": _json_string_value(line, "goal", ""),
                            "gold_path_length": _json_array_len(line, "gold_path"),
                            "num_local_steps": _json_nested_int(line, "dataset_stats", "num_local_steps"),
                            "num_states": _json_int_value(line, "num_states"),
                            "num_edges": _json_int_value(line, "num_edges"),
                            "num_trajectories": _json_int_value(line, "num_trajectories"),
                            "total_neg_actions": _json_nested_int(line, "dataset_stats", "total_neg_actions"),
                            "max_step_negatives": max(step_negative_counts, default=0),
                            "step_negative_counts": step_negative_counts,
                            "file_name": file_path.name,
                            "file_path": str(file_path),
                            "line_number": line_number,
                            "offset": offset,
                        }
                    self.records.append(summary)
                    self._record_map[task_id] = summary
                    if self.max_index_tasks and len(self.records) >= self.max_index_tasks:
                        return

    @staticmethod
    def _line_looks_grouped_sample(line: str) -> bool:
        has_gold_candidate = '"positive"' in line or '"gold"' in line
        return '"history"' in line and (
            '"candidates"' in line or (has_gold_candidate and '"negative"' in line)
        )

    @staticmethod
    def _line_looks_pairwise(line: str) -> bool:
        has_gold_candidate = '"positive"' in line or '"gold"' in line
        return '"source_sample_id"' in line and has_gold_candidate and '"negative"' in line

    @staticmethod
    def _is_pairwise_sample(sample: Dict) -> bool:
        if "source_sample_id" not in sample:
            return False
        if ("positive" in sample or "gold" in sample) and "negative" in sample:
            return True
        candidates = sample.get("candidates")
        return isinstance(candidates, dict) and ("gold" in candidates or "positive" in candidates) and "negative" in candidates

    def _add_pairwise_group_summary(
        self,
        sample: Dict,
        file_path: Path,
        line_number: int,
        offset: int,
        inferred_domain: str,
    ) -> None:
        source_sample_id = sample.get("source_sample_id") or (
            f"{sample.get('task_id', 'unknown')}:step_{sample.get('step_index', 0)}"
        )
        item_id = f"{file_path.name}:group:{source_sample_id}"
        summary = self._record_map.get(item_id)
        if summary is None:
            if self.max_index_tasks and len(self.records) >= self.max_index_tasks:
                return
            summary = self._pairwise_group_summary(
                sample,
                item_id,
                file_path,
                line_number,
                offset,
                inferred_domain,
            )
            self.records.append(summary)
            self._record_map[item_id] = summary

        summary["pair_offsets"].append({
            "file_path": str(file_path),
            "line_number": line_number,
            "offset": offset,
            "pair_id": sample.get("pair_id", ""),
        })
        pair_count = len(summary["pair_offsets"])
        summary["pairwise_pairs"] = pair_count
        summary["total_neg_actions"] = pair_count
        summary["max_step_negatives"] = pair_count
        summary["step_negative_counts"] = [pair_count]
        summary["num_edges"] = pair_count + 1
        summary["num_states"] = len(sample.get("history", [])) + pair_count + 1

    def _pairwise_group_summary(
        self,
        sample: Dict,
        item_id: str,
        file_path: Path,
        line_number: int,
        offset: int,
        inferred_domain: str,
    ) -> Dict:
        history = sample.get("history", [])
        source_sample_id = sample.get("source_sample_id") or (
            f"{sample.get('task_id', 'unknown')}:step_{sample.get('step_index', 0)}"
        )
        return {
            "id": item_id,
            "domain": sample.get("domain", inferred_domain),
            "goal": sample.get("goal", ""),
            "gold_path_length": len(history) + 1,
            "num_local_steps": 1,
            "num_states": len(history) + 2,
            "num_edges": 2,
            "num_trajectories": 1,
            "total_neg_actions": 0,
            "max_step_negatives": 0,
            "step_negative_counts": [0],
            "file_name": file_path.name,
            "file_path": str(file_path),
            "line_number": line_number,
            "offset": offset,
            "raw_task_id": sample.get("task_id", ""),
            "sample_step_index": sample.get("step_index", 0),
            "source_sample_id": source_sample_id,
            "record_format": "pairwise_group",
            "pairwise_pairs": 0,
            "pair_offsets": [],
        }

    def _grouped_sample_summary(
        self,
        sample: Dict,
        item_id: str,
        file_path: Path,
        line_number: int,
        offset: int,
        inferred_domain: str,
    ) -> Dict:
        history = sample.get("history", [])
        candidates = self._sample_candidates(sample)
        num_negatives = int(sample.get("num_negatives", max(0, len(candidates) - 1)) or 0)
        record_format = "pairwise_sample" if self._is_pairwise_sample(sample) else "grouped_sample"
        return {
            "id": item_id,
            "domain": sample.get("domain", inferred_domain),
            "goal": sample.get("goal", ""),
            "gold_path_length": len(history) + 1,
            "num_local_steps": 1,
            "num_states": len(history) + len(candidates),
            "num_edges": len(candidates),
            "num_trajectories": 1,
            "total_neg_actions": num_negatives,
            "max_step_negatives": num_negatives,
            "step_negative_counts": [num_negatives],
            "file_name": file_path.name,
            "file_path": str(file_path),
            "line_number": line_number,
            "offset": offset,
            "raw_task_id": sample.get("task_id", ""),
            "sample_step_index": sample.get("step_index", 0),
            "source_sample_id": sample.get("source_sample_id", ""),
            "pair_id": sample.get("pair_id", ""),
            "record_format": record_format,
            "pairwise_pairs": 1 if record_format == "pairwise_sample" else 0,
        }

    @staticmethod
    def _sample_candidates(sample: Dict) -> List[Dict]:
        def add_candidate(output: List[Dict], candidate: object, label: str) -> None:
            if isinstance(candidate, dict):
                normalized = dict(candidate)
                normalized.setdefault("label", label)
                output.append(normalized)

        def add_negative_candidates(output: List[Dict], candidate: object) -> None:
            if isinstance(candidate, list):
                for entry in candidate:
                    add_candidate(output, entry, "negative")
            else:
                add_candidate(output, candidate, "negative")

        raw_candidates = sample.get("candidates")
        if isinstance(raw_candidates, list) and raw_candidates:
            return raw_candidates

        candidates: List[Dict] = []
        if isinstance(raw_candidates, dict):
            add_candidate(candidates, raw_candidates.get("gold") or raw_candidates.get("positive"), "gold")
            add_negative_candidates(candidates, raw_candidates.get("negative"))
            if candidates:
                return candidates

        add_candidate(candidates, sample.get("gold") or sample.get("positive"), "gold")
        add_negative_candidates(candidates, sample.get("negative"))
        return candidates

    def metadata(self) -> Dict:
        domain_counts: Dict[str, int] = {}
        for record in self.records:
            domain = record["domain"] or "unknown"
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

        domains = [
            {"domain": domain, "count": count}
            for domain, count in sorted(domain_counts.items())
        ]

        if self.records:
            subset_note = ""
            if self.max_index_tasks:
                subset_note = f" Limited to first {self.max_index_tasks} samples for faster startup."
            pairwise_note = " Pairwise samples are grouped by source sample." if self.group_pairwise else ""
            message = (
                f"Indexed {len(self.records)} samples from {self.input_dir}.{subset_note}{pairwise_note} "
                f"Use SSH port forwarding if the server is running on a cluster node."
            )
        else:
            message = (
                f"No JSONL files found in {self.input_dir}. "
                f"Run scripts/build_go_browse_preference_trees.py first."
            )

        return {
            "input_dir": str(self.input_dir),
            "dataset_root": str(self.dataset_root),
            "total_tasks": len(self.records),
            "total_samples": len(self.records),
            "group_pairwise": self.group_pairwise,
            "domains": domains,
            "message": message,
        }

    def search(
        self,
        domain: str = "",
        query: str = "",
        limit: int = 250,
        min_gold: int = 0,
        min_steps: int = 0,
        min_negatives: int = 0,
        sort: str = "default",
    ) -> Dict:
        normalized_query = query.casefold().strip()
        matches = []
        for record in self.records:
            if domain and record["domain"] != domain:
                continue
            if normalized_query and normalized_query not in record["goal"].casefold():
                continue
            if record.get("gold_path_length", 0) < min_gold:
                continue
            if record.get("num_local_steps", 0) < min_steps:
                continue
            if record.get("max_step_negatives", 0) < min_negatives:
                continue
            matches.append(record)

        sort_keys = {
            "gold_desc": lambda record: (record.get("gold_path_length", 0), record.get("num_local_steps", 0), record.get("total_neg_actions", 0)),
            "steps_desc": lambda record: (record.get("num_local_steps", 0), record.get("gold_path_length", 0), record.get("total_neg_actions", 0)),
            "negatives_desc": lambda record: (record.get("max_step_negatives", 0), record.get("total_neg_actions", 0), record.get("num_local_steps", 0)),
            "trajectories_desc": lambda record: (record.get("num_trajectories", 0), record.get("gold_path_length", 0), record.get("num_local_steps", 0)),
        }
        if sort in sort_keys:
            matches.sort(key=sort_keys[sort], reverse=True)

        results = matches if limit <= 0 else matches[:limit]
        message = ""
        if not results:
            message = "No samples matched the current filters."
        elif limit > 0 and len(matches) > len(results):
            message = f"Showing {len(results)} of {len(matches)} matching samples. Increase the limit to see more."

        return {"tasks": results, "message": message, "total_matches": len(matches)}

    def _image_url(self, raw_path: Optional[str]) -> str:
        if not raw_path:
            return ""
        return "/image?path=" + quote(raw_path, safe="")

    def load_task(self, task_id: str) -> Optional[Dict]:
        summary = self._record_map.get(task_id)
        if summary is None:
            return None

        if summary.get("record_format") == "pairwise_group":
            record = self._load_pairwise_group(summary)
        else:
            file_path = Path(summary["file_path"])
            with file_path.open("r", encoding="utf-8") as handle:
                handle.seek(summary["offset"])
                record = json.loads(handle.readline())

        if self._is_pairwise_sample(record):
            record = self._pairwise_sample_to_grouped_sample(record)

        if "candidates" in record and "history" in record and "local_steps" not in record:
            record = self._grouped_sample_to_task(record)

        nodes = record.get("nodes", {})
        for node in nodes.values():
            node["screenshot_url"] = self._image_url(node.get("screenshot_path", ""))
        decorated_steps = []
        for step in record.get("local_steps", []):
            current_node = nodes.get(step.get("state_id", ""), {})
            gold_next_state = step.get("gold_next_state", "")
            gold_next_node = nodes.get(gold_next_state, {})

            negatives = []
            for negative in step.get("negative_actions", []):
                next_state = negative.get("next_state", "")
                next_node = nodes.get(next_state, {})
                next_screenshot = negative.get("next_screenshot") or next_node.get("screenshot_path", "")
                negatives.append({
                    **negative,
                    "next_url": next_node.get("url", ""),
                    "next_obs": next_node.get("obs_snippet", ""),
                    "next_screenshot_url": self._image_url(next_screenshot),
                })

            current_screenshot = step.get("screenshot_path") or current_node.get("screenshot_path", "")
            gold_next_screenshot = step.get("gold_next_screenshot") or gold_next_node.get("screenshot_path", "")
            decorated_steps.append({
                **step,
                "current_url": current_node.get("url", ""),
                "current_obs": current_node.get("obs_snippet", ""),
                "current_screenshot_url": self._image_url(current_screenshot),
                "gold_next_url": gold_next_node.get("url", ""),
                "gold_next_obs": gold_next_node.get("obs_snippet", ""),
                "gold_next_screenshot_url": self._image_url(gold_next_screenshot),
                "negative_actions": negatives,
            })

        record["file_name"] = summary["file_name"]
        record["domain"] = record.get("domain", summary["domain"])
        record["record_format"] = record.get("record_format", summary.get("record_format", "preference_tree"))
        record["source_sample_id"] = record.get("source_sample_id", summary.get("source_sample_id", ""))
        record["pair_id"] = record.get("pair_id", summary.get("pair_id", ""))
        record["pairwise_pairs"] = record.get("pairwise_pairs", summary.get("pairwise_pairs", 0))
        record["local_steps"] = decorated_steps
        return record

    def _load_pairwise_group(self, summary: Dict) -> Dict:
        pairs = []
        for entry in summary.get("pair_offsets", []):
            file_path = Path(entry["file_path"])
            with file_path.open("r", encoding="utf-8") as handle:
                handle.seek(entry["offset"])
                pair = json.loads(handle.readline())
            pair["_viewer_line_number"] = entry.get("line_number")
            pairs.append(pair)
        return self._pairwise_group_to_grouped_sample(pairs)

    def _pairwise_sample_to_grouped_sample(self, sample: Dict) -> Dict:
        grouped = dict(sample)
        grouped["candidates"] = self._sample_candidates(sample)
        grouped["num_candidates"] = len(grouped["candidates"])
        grouped["num_negatives"] = max(0, len(grouped["candidates"]) - 1)
        grouped["record_format"] = "pairwise_sample"
        grouped["pairwise_pairs"] = 1
        return grouped

    def _pairwise_group_to_grouped_sample(self, pairs: List[Dict]) -> Dict:
        if not pairs:
            return {}

        first = pairs[0]
        positive = dict(first.get("gold") or first.get("positive") or {})
        if not positive:
            positive = next(
                (dict(candidate) for candidate in self._sample_candidates(first) if candidate.get("label") == "gold"),
                {},
            )
        if positive:
            positive["label"] = "gold"

        negatives = []
        for index, pair in enumerate(pairs):
            negative = dict(pair.get("negative") or {})
            if not negative:
                negative = next(
                    (dict(candidate) for candidate in self._sample_candidates(pair) if candidate.get("label") == "negative"),
                    {},
                )
            if not negative:
                continue
            negative["label"] = "negative"
            negative["pair_id"] = pair.get("pair_id", "")
            negative["pair_index"] = index
            if pair.get("_viewer_line_number") is not None:
                negative["pair_line_number"] = pair["_viewer_line_number"]
            negatives.append(negative)

        candidates = ([positive] if positive else []) + negatives
        return {
            "task_id": first.get("task_id"),
            "goal": first.get("goal", ""),
            "domain": first.get("domain", "unknown"),
            "step_index": first.get("step_index"),
            "raw_step_index": first.get("raw_step_index"),
            "source_file": first.get("source_file"),
            "history": first.get("history", []),
            "current_state": first.get("current_state", {}),
            "candidates": candidates,
            "num_candidates": len(candidates),
            "num_negatives": len(negatives),
            "num_soft_negatives": sum(1 for candidate in negatives if candidate.get("soft_negative")),
            "num_duplicate_fill_negatives": sum(1 for candidate in negatives if candidate.get("duplicate_fill")),
            "source_sample_id": first.get("source_sample_id", ""),
            "pair_ids": [pair.get("pair_id", "") for pair in pairs],
            "pairwise_pairs": len(pairs),
            "pairwise_group": True,
            "record_format": "pairwise_group",
        }

    def _grouped_sample_to_task(self, sample: Dict) -> Dict:
        nodes: Dict[str, Dict] = {}

        def add_node(state_id: Optional[str], screenshot: Optional[str], url: str = "", obs: str = "") -> None:
            if not state_id:
                return
            if state_id not in nodes:
                nodes[state_id] = {
                    "state_id": state_id,
                    "screenshot_path": screenshot,
                    "url": url,
                    "obs_snippet": obs,
                }

        history = sample.get("history", [])
        for entry in history:
            add_node(
                entry.get("state_id"),
                entry.get("screenshot"),
                entry.get("url", ""),
                entry.get("obs", ""),
            )

        current_state = sample.get("current_state", {})
        add_node(
            current_state.get("state_id"),
            current_state.get("screenshot"),
            current_state.get("url", ""),
            current_state.get("obs", ""),
        )

        candidates = self._sample_candidates(sample)
        gold_candidate = next((candidate for candidate in candidates if candidate.get("label") == "gold"), None)
        if gold_candidate is None and candidates:
            gold_candidate = candidates[0]

        for candidate in candidates:
            add_node(
                candidate.get("next_state"),
                candidate.get("next_screenshot"),
                candidate.get("next_url", ""),
                candidate.get("next_obs", ""),
            )

        negative_actions = []
        for candidate in candidates:
            if candidate is gold_candidate or candidate.get("label") == "gold":
                continue
            negative_actions.append({
                "action": candidate.get("action", ""),
                "negative_type": candidate.get("negative_type", "negative"),
                "negative_source": candidate.get("negative_source", ""),
                "reason": candidate.get("reason", ""),
                "detour_length": candidate.get("detour_length"),
                "pair_id": candidate.get("pair_id", ""),
                "pair_index": candidate.get("pair_index"),
                "pair_line_number": candidate.get("pair_line_number"),
                "soft_negative": candidate.get("soft_negative"),
                "state_negative_type": candidate.get("state_negative_type", ""),
                "next_state": candidate.get("next_state"),
                "next_screenshot": candidate.get("next_screenshot"),
                "next_url": candidate.get("next_url", ""),
                "next_obs": candidate.get("next_obs", ""),
            })

        current_id = current_state.get("state_id") or (history[-1].get("state_id") if history else "")
        gold_next = (gold_candidate or {}).get("next_state", "")
        gold_path = [entry.get("state_id") for entry in history if entry.get("state_id")]
        if current_id and (not gold_path or gold_path[-1] != current_id):
            gold_path.append(current_id)
        if gold_next and (not gold_path or gold_path[-1] != gold_next):
            gold_path.append(gold_next)

        gold_edges = []
        for index in range(max(0, len(gold_path) - 1)):
            source_state = gold_path[index]
            target_state = gold_path[index + 1]
            action = ""
            if index < len(history) - 1:
                action = history[index].get("action_to_next") or history[index + 1].get("action_from_prev") or ""
            if not action and source_state == current_id and target_state == gold_next:
                action = (gold_candidate or {}).get("action", "")
            gold_edges.append({
                "from": source_state,
                "to": target_state,
                "action": action,
                "kind": "gold_choice" if source_state == current_id and target_state == gold_next else "gold_history",
            })

        local_step = {
            "step_index": sample.get("step_index", max(0, len(gold_path) - 2)),
            "state_id": current_id,
            "screenshot_path": current_state.get("screenshot") or (history[-1].get("screenshot") if history else None),
            "gold_action": (gold_candidate or {}).get("action", ""),
            "gold_next_state": gold_next,
            "gold_next_screenshot": (gold_candidate or {}).get("next_screenshot"),
            "gold_next_url": (gold_candidate or {}).get("next_url", ""),
            "gold_next_obs": (gold_candidate or {}).get("next_obs", ""),
            "negative_actions": negative_actions,
            "num_negatives": len(negative_actions),
            "neg_type_counts": {},
            "zero_neg_reason": None,
        }

        return {
            "goal": sample.get("goal", ""),
            "domain": sample.get("domain", "unknown"),
            "has_gold_path": bool(gold_path),
            "gold_path": gold_path,
            "nodes": nodes,
            "edges": gold_edges,
            "gold_edges": gold_edges,
            "negative_paths": [],
            "num_trajectories": 1,
            "num_states": len(nodes),
            "num_edges": len(candidates),
            "num_negative_paths": 0,
            "local_steps": [local_step],
            "dataset_stats": {
                "num_local_steps": 1,
                "total_neg_actions": len(negative_actions),
            },
            "grouped_sample": True,
            "raw_task_id": sample.get("task_id", ""),
            "raw_step_index": sample.get("step_index", 0),
            "num_candidates": sample.get("num_candidates", len(candidates)),
            "num_negatives": sample.get("num_negatives", len(negative_actions)),
            "record_format": sample.get("record_format", "grouped_sample"),
            "source_sample_id": sample.get("source_sample_id", ""),
            "pair_id": sample.get("pair_id", ""),
            "pairwise_pairs": sample.get("pairwise_pairs", 0),
            "pairwise_group": bool(sample.get("pairwise_group")),
            "pair_ids": sample.get("pair_ids", []),
        }

    def resolve_image(self, raw_path: str) -> Optional[Path]:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = (self.input_base_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()

        if not candidate.is_file():
            return None

        for root in self.allowed_roots:
            if _is_within(candidate, root):
                return candidate
        return None


class ViewerHandler(BaseHTTPRequestHandler):
    store: PreferenceTreeStore

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(INDEX_HTML)
            return

        if parsed.path == "/api/meta":
            self._send_json(self.store.metadata())
            return

        if parsed.path == "/api/tasks":
            query = parse_qs(parsed.query)
            domain = query.get("domain", [""])[0]
            search = query.get("query", [""])[0]
            limit = _parse_int(query.get("limit", ["250"])[0], 250)
            min_gold = _parse_int(query.get("min_gold", ["0"])[0])
            min_steps = _parse_int(query.get("min_steps", ["0"])[0])
            min_negatives = _parse_int(query.get("min_negatives", ["0"])[0])
            sort = query.get("sort", ["default"])[0]
            self._send_json(self.store.search(
                domain=domain,
                query=search,
                limit=limit,
                min_gold=min_gold,
                min_steps=min_steps,
                min_negatives=min_negatives,
                sort=sort,
            ))
            return

        if parsed.path == "/api/task":
            task_id = parse_qs(parsed.query).get("id", [""])[0]
            record = self.store.load_task(task_id)
            if record is None:
                self.send_error(404, "Sample not found")
                return
            self._send_json(record)
            return

        if parsed.path == "/image":
            raw_path = parse_qs(parsed.query).get("path", [""])[0]
            resolved = self.store.resolve_image(unquote(raw_path))
            if resolved is None:
                self.send_error(404, "Image not found")
                return
            data = resolved.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(404, "Not found")

    def log_message(self, fmt: str, *args) -> None:
        print(f"[viewer] {self.address_string()} {fmt % args}")

    def _send_html(self, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: Dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve Go-Browse preference tree JSONL files in a simple web UI."
    )
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_PREFERENCE_TREES_DIR,
        help="Directory containing JSONL files, or one JSONL file",
    )
    parser.add_argument(
        "--dataset_root",
        default=str(DEFAULT_GO_BROWSE_ROOT),
        help="Allowed root for absolute screenshot paths",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument(
        "--max_index_tasks",
        type=int,
        default=0,
        help="Only index the first N samples at startup. 0 indexes all samples.",
    )
    parser.add_argument(
        "--group_pairwise",
        action="store_true",
        help="Group pairwise-expanded samples by source_sample_id into one multi-choice view.",
    )
    args = parser.parse_args()

    store = PreferenceTreeStore(
        args.input_dir,
        args.dataset_root,
        max_index_tasks=args.max_index_tasks,
        group_pairwise=args.group_pairwise,
    )
    ViewerHandler.store = store

    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    print(f"Viewer indexed {len(store.records)} samples from {store.input_dir}")
    print(f"Open http://{args.host}:{args.port}")
    print(
        f"SSH tunnel example: ssh -N -L {args.port}:127.0.0.1:{args.port} "
        f"<your-user>@<cluster-host>"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping viewer...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
