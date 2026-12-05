# -*- coding: utf-8 -*-
"""Enlighten 影音網站（https://video.enlighten.org.tw/zh-tw/）老師與集數自動爬蟲。"""
from __future__ import annotations

import concurrent.futures
import html as html_lib
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

APP_ROOT = Path(__file__).resolve().parent
CATALOG_PATH = APP_ROOT / "enlighten_catalog.json"
BASE_URL = "https://video.enlighten.org.tw"
INDEX_URL = f"{BASE_URL}/zh-tw/"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def _fetch_html(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _clean_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = html_lib.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def discover_series_paths() -> list[str]:
    """從首頁擷取所有系列頁面路徑（例如 /zh-tw/a/a29 .. /zh-tw/a/a01），由新到舊排序。"""
    page = _fetch_html(INDEX_URL)
    paths = sorted(set(re.findall(r'href=["\'](/zh-tw/a/a\d+)["\']', page)), reverse=True)
    return paths


def _parse_series_page(series_path: str) -> list[dict[str, str]]:
    """解析單一系列頁面的所有集數與講者老師。"""
    url = f"{BASE_URL}{series_path}"
    series_id = series_path.rsplit("/", 1)[-1]
    page = _fetch_html(url)
    rows = re.findall(r'<tr\s+class="cat-list-row\d+"[^>]*>(.*?)</tr>', page, re.S | re.I)
    items: list[dict[str, str]] = []
    for row in rows:
        link_m = re.search(
            r'<a[^>]+href=["\'](/zh-tw/a/[^"\']+)["\'][^>]*>(.*?)</a>',
            row,
            re.S | re.I,
        )
        author_m = re.search(
            r'<td[^>]*class="[^"]*list-author[^"]*"[^>]*>(.*?)</td>',
            row,
            re.S | re.I,
        )
        if not link_m or not author_m:
            continue
        ep_href = link_m.group(1).strip()
        title = _clean_text(link_m.group(2))
        teacher = _clean_text(author_m.group(1))
        if not teacher:
            continue
        ep_num_m = re.search(r"_(\d+)$", ep_href)
        ep_num = ep_num_m.group(1) if ep_num_m else ""
        items.append(
            {
                "teacher": teacher,
                "url": f"{BASE_URL}{ep_href}",
                "title": title,
                "series": series_id,
                "episode": ep_num,
            }
        )
    return items


def crawl_enlighten_catalog(
    log_cb: Callable[[str], None] | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """爬取 Enlighten 全站系列頁，建立「老師 -> 所有集數連結」目錄並存檔。"""
    if log_cb:
        log_cb("正在掃描 Enlighten 首頁系列清單...")
    series_paths = discover_series_paths()
    if log_cb:
        log_cb(f"找到 {len(series_paths)} 個系列，開始並行解析各集講者與連結...")

    teachers: dict[str, list[dict[str, str]]] = {}
    seen_urls: set[str] = set()
    total_episodes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_parse_series_page, sp): sp for sp in series_paths}
        for fut in concurrent.futures.as_completed(future_map):
            sp = future_map[fut]
            try:
                items = fut.result()
            except Exception as e:
                if log_cb:
                    log_cb(f"系列 {sp} 解析略過：{e}")
                continue
            for it in items:
                u = it["url"]
                if u in seen_urls:
                    continue
                seen_urls.add(u)
                tname = it["teacher"]
                teachers.setdefault(tname, []).append(
                    {
                        "url": u,
                        "title": it["title"],
                        "series": it["series"],
                        "episode": it["episode"],
                    }
                )
                total_episodes += 1

    # 每位老師的集數依系列由新到舊排序（優先取最新 1080p 集數）
    for tname, eps in teachers.items():
        eps.sort(key=lambda x: (x.get("series", ""), x.get("episode", "")), reverse=True)

    sorted_teachers = dict(sorted(teachers.items(), key=lambda kv: (-len(kv[1]), kv[0])))

    catalog = {
        "source": INDEX_URL,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "series_count": len(series_paths),
        "teacher_count": len(sorted_teachers),
        "episode_count": total_episodes,
        "teachers": sorted_teachers,
    }
    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    if log_cb:
        log_cb(
            f"Enlighten 目錄建立完成：共 {catalog['teacher_count']} 位老師、{catalog['episode_count']} 集影片。"
        )
    return catalog


def load_enlighten_catalog() -> dict[str, Any]:
    if CATALOG_PATH.exists():
        return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {
        "source": INDEX_URL,
        "updated_at": None,
        "series_count": 0,
        "teacher_count": 0,
        "episode_count": 0,
        "teachers": {},
    }


def _normalize_teacher_key(name: str) -> str:
    s = name.strip()
    s = re.sub(r"[_-].*$", "", s)
    s = s.replace("老師", "").replace("親教師", "").strip()
    return s


def get_teacher_episodes(
    teacher_name: str,
    auto_crawl: bool = True,
    log_cb: Callable[[str], None] | None = None,
) -> list[dict[str, str]]:
    """依老師名稱查詢其所有 Enlighten 集數連結（支援精準與去稱謂比對）。"""
    catalog = load_enlighten_catalog()
    if not catalog.get("teachers") and auto_crawl:
        catalog = crawl_enlighten_catalog(log_cb=log_cb)

    teachers: dict[str, list[dict[str, str]]] = catalog.get("teachers", {})
    if teacher_name in teachers:
        return list(teachers[teacher_name])

    key = _normalize_teacher_key(teacher_name)
    if not key:
        return []
    for tname, eps in teachers.items():
        if _normalize_teacher_key(tname) == key or key in tname:
            return list(eps)
    return []


def series_sort_key(series: str) -> tuple[str, int]:
    """系列代號排序鍵：a29 > a20 > a09。"""
    s = (series or "").strip().lower()
    m = re.match(r"^([a-z]+)(\d+)$", s)
    if not m:
        return (s, 0)
    return (m.group(1), int(m.group(2)))


def episode_recency_key(ep: dict[str, str]) -> tuple:
    """越新越大。有 upload_date(YYYYMMDD) 時日期優先，否則系列+集數。"""
    ud = str(ep.get("upload_date") or "")
    if re.fullmatch(r"\d{8}", ud):
        return (1, ud, series_sort_key(ep.get("series", "")), str(ep.get("episode", "")).zfill(4))
    return (0, "00000000", series_sort_key(ep.get("series", "")), str(ep.get("episode", "")).zfill(4))


def filter_episodes_by_min_series(
    episodes: list[dict[str, str]],
    min_series: str,
) -> list[dict[str, str]]:
    """過濾掉比 min_series 更舊的集數。若過濾後為空則退回原清單（讓上層改走舊片警示／allow-old）。"""
    floor = series_sort_key(min_series)
    kept = [ep for ep in episodes if series_sort_key(ep.get("series", "")) >= floor]
    return kept if kept else list(episodes)


def rank_episodes_newest_first(
    episodes: list[dict[str, str]],
    min_series: str | None = None,
    prefer_min_series: bool = True,
) -> list[dict[str, str]]:
    """由新到舊排序。prefer_min_series=True 時先嘗試系列門檻內；若空則退回全清單。"""
    eps = list(episodes)
    if prefer_min_series and min_series:
        filtered = filter_episodes_by_min_series(eps, min_series)
        # filter 在空時會退回原清單；若原清單全低於門檻，標記由呼叫端處理
        eps = filtered
    eps.sort(key=episode_recency_key, reverse=True)
    return eps
