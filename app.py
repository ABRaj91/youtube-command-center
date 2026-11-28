"""
Neural Hub — YouTube Multi-Channel Dashboard Backend
=====================================================

Flask application providing REST API endpoints for managing up to 3 YouTube
accounts via OAuth 2.0, fetching channel statistics, analytics, revenue data,
trending videos, and AI-powered content suggestions.
"""

import json
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from cachetools import TTLCache
from flask import Flask, jsonify, redirect, request, session, url_for, render_template
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("neuralhub")

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TOKENS_DIR = BASE_DIR / "tokens"
TOKENS_DIR.mkdir(exist_ok=True)

CONFIG_PATH = BASE_DIR / "config.json"

# Default configuration (overridden by config.json when present)
_default_config = {
    "max_accounts": 5,
    "cache_ttl_seconds": 300,
    "region_code": "US",
    "analytics_days": 28,
    "max_top_videos": 10,
    "max_recent_videos": 10,
    "max_trending": 10,
}


def _load_config() -> dict:
    """Load application configuration from *config.json*, falling back to
    sensible defaults for any missing keys."""
    config = dict(_default_config)
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                config.update(json.load(fh))
            logger.info("Configuration loaded from %s", CONFIG_PATH)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load config.json, using defaults: %s", exc)
    else:
        logger.info("config.json not found — using default configuration")
    return config


CONFIG = _load_config()
MAX_ACCOUNTS = min(5, max(1, int(CONFIG.get("max_accounts", 5))))
CLIENT_SECRET_PATH = BASE_DIR / CONFIG.get("oauth", {}).get("client_secret_file", "client_secret.json")

# Channel gradient colours for UI cards (up to 5 channels)
CHANNEL_COLORS = [
    {"from": "#ef4444", "to": "#f97316"},
    {"from": "#8b5cf6", "to": "#ec4899"},
    {"from": "#06b6d4", "to": "#3b82f6"},
    {"from": "#10b981", "to": "#14b8a6"},
    {"from": "#f59e0b", "to": "#eab308"},
]

# OAuth scopes required for the full feature set
SCOPES = CONFIG.get("oauth", {}).get(
    "scopes",
    [
        "https://www.googleapis.com/auth/youtube.readonly",
        "https://www.googleapis.com/auth/youtube.force-ssl",
        "https://www.googleapis.com/auth/yt-analytics.readonly",
        "https://www.googleapis.com/auth/yt-analytics-monetary.readonly",
    ],
)

# ---------------------------------------------------------------------------
# Flask App
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))

# Allow OAuth over HTTP during local development
os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
_cache_ttl = CONFIG.get("cache_ttl_seconds", CONFIG.get("cache_ttl", 300))
_cache = TTLCache(maxsize=256, ttl=_cache_ttl)


def cache_key(endpoint: str, account_index: int | str = "", extra: str = "") -> str:
    """Build a deterministic cache key."""
    return f"{endpoint}_{account_index}_{extra}"


def cached(endpoint_name: str, account_param: str | None = None):
    """Decorator that caches a view's JSON-serialisable return value.

    Parameters
    ----------
    endpoint_name:
        Logical name used as part of the cache key.
    account_param:
        Name of the view kwarg that carries the account index (if any).
    """

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            acct = kwargs.get(account_param, "") if account_param else ""
            days_arg = request.args.get("days", "")
            key = cache_key(endpoint_name, acct, days_arg)
            if key in _cache:
                logger.debug("Cache HIT for %s", key)
                payload, status_code = _cache[key]
                return jsonify(payload), status_code
            result = fn(*args, **kwargs)
            if isinstance(result, (dict, list)):
                _cache[key] = (result, 200)
                return jsonify(result), 200
            elif isinstance(result, tuple) and len(result) >= 2:
                body, status_code = result[0], result[1]
                if 200 <= status_code < 300:
                    payload = body.get_json() if hasattr(body, "get_json") else body
                    if payload is not None:
                        _cache[key] = (payload, status_code)
            elif hasattr(result, "status_code") and 200 <= result.status_code < 300:
                payload = result.get_json(silent=True)
                if payload is not None:
                    _cache[key] = (payload, result.status_code)
            return result

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Token / Credential helpers
# ---------------------------------------------------------------------------

def _token_path(account_index: int) -> Path:
    """Return the filesystem path for a given account's token file."""
    return TOKENS_DIR / f"account_{account_index}.json"


def _load_credentials(account_index: int) -> Credentials | None:
    """Load OAuth credentials from disk for *account_index*.

    Returns ``None`` if no token file exists or the file is malformed.
    """
    path = _token_path(account_index)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            info = json.load(fh)
        token_scopes = info.get("scopes") or [
            "https://www.googleapis.com/auth/youtube.readonly",
            "https://www.googleapis.com/auth/yt-analytics.readonly",
            "https://www.googleapis.com/auth/yt-analytics-monetary.readonly",
        ]
        creds = Credentials.from_authorized_user_info(info, token_scopes)
        return creds
    except Exception as exc:
        logger.warning("Failed to load credentials for account %d: %s", account_index, exc)
        return None


def _save_credentials(account_index: int, creds: Credentials) -> None:
    """Persist OAuth credentials for *account_index* to disk."""
    data = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "expiry": creds.expiry.isoformat() if creds.expiry else None,
        "scopes": list(creds.scopes) if creds.scopes else SCOPES,
    }
    path = _token_path(account_index)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    logger.info("Credentials saved for account %d", account_index)


def _ensure_valid_credentials(account_index: int) -> Credentials | None:
    """Load credentials and refresh them if expired.

    Returns refreshed ``Credentials`` or ``None`` if unavailable / refresh
    fails.
    """
    creds = _load_credentials(account_index)
    if creds is None:
        return None
    if creds.valid:
        return creds
    if creds.expired and creds.refresh_token:
        try:
            from google.auth.transport.requests import Request
            creds.refresh(Request())
            _save_credentials(account_index, creds)
            logger.info("Token refreshed for account %d", account_index)
            return creds
        except Exception as exc:
            logger.warning("Token refresh failed for account %d: %s", account_index, exc)
            return None
    return None


# ---------------------------------------------------------------------------
# YouTube service builders
# ---------------------------------------------------------------------------

def get_youtube_service(account_index: int):
    """Build and return an authorised YouTube Data API v3 service.

    Raises
    ------
    PermissionError
        If credentials are missing or invalid.
    """
    creds = _ensure_valid_credentials(account_index)
    if creds is None:
        raise PermissionError(f"Account {account_index} is not authenticated or token refresh failed.")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def get_analytics_service(account_index: int):
    """Build and return an authorised YouTube Analytics API v2 service.

    Raises
    ------
    PermissionError
        If credentials are missing or invalid.
    """
    creds = _ensure_valid_credentials(account_index)
    if creds is None:
        raise PermissionError(f"Account {account_index} is not authenticated or token refresh failed.")
    return build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _parse_iso8601_duration(duration: str) -> int:
    """Parse an ISO 8601 duration string (e.g. ``PT1H2M3S``) into total
    seconds.

    Handles the subset produced by YouTube: ``PT[[<h>H][<m>M][<s>S]]``.
    """
    match = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duration or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    secs = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + secs


def _is_short(duration_str: str) -> bool:
    """Return ``True`` if the video duration qualifies as a YouTube Short
    (≤ 60 seconds)."""
    return _parse_iso8601_duration(duration_str) <= 60


def _get_account_config(index: int) -> dict:
    """Return the account metadata entry from *config.json* for *index*."""
    accounts = CONFIG.get("accounts", [])
    if index < len(accounts) and isinstance(accounts[index], dict):
        return accounts[index]
    labels = CONFIG.get("account_labels", ["Account 1", "Account 2", "Account 3"])
    label = labels[index] if index < len(labels) else f"Account {index + 1}"
    colors = CHANNEL_COLORS[index % len(CHANNEL_COLORS)]
    return {
        "name": label,
        "label": label,
        "color_from": colors["from"],
        "color_to": colors["to"],
        "avatar_letter": str(index + 1),
    }


def _get_account_label(index: int) -> str:
    """Return the human-readable label for an account slot."""
    acct_cfg = _get_account_config(index)
    return acct_cfg.get("label") or acct_cfg.get("name") or f"Account {index + 1}"


_TOPIC_CATEGORY_MAP: dict[str, tuple[str, str]] = {
    "/m/04rlf": ("Music", "10"),
    "/m/02mscn": ("Christian music", "10"),
    "/m/0yz11": ("Electronic music", "10"),
    "/m/02lkt": ("Hip hop music", "10"),
    "/m/028sqc": ("Classical music", "10"),
    "/m/0glt670": ("R&B/Soul", "10"),
    "/m/064t9": ("Pop music", "10"),
    "/m/06cqb": ("Reggae", "10"),
    "/m/06j6l": ("Rock music", "10"),
    "/m/019_rr": ("Lifestyle", "22"),
    "/m/032tl": ("Fashion", "26"),
    "/m/027x7n": ("Fitness", "17"),
    "/m/02wbm": ("Food", "26"),
    "/m/03glg": ("Hobby", "26"),
    "/m/068hy": ("Pets", "15"),
    "/m/041xxh": ("Beauty", "26"),
    "/m/07c1v": ("Technology", "28"),
    "/m/07bxq": ("Tourism", "19"),
    "/m/02jjt": ("Entertainment", "24"),
    "/m/09kqc": ("Humor", "23"),
    "/m/02vxn": ("Movies", "1"),
    "/m/05qjc": ("Performing arts", "24"),
    "/m/066wd": ("Sports", "17"),
    "/m/0f2f9": ("TV shows", "24"),
    "/m/01k8wb": ("Knowledge", "27"),
    "/m/098wr": ("Society", "25"),
    "/m/0kt51": ("Health", "26"),
    "/m/0g293": ("Vehicles", "2"),
    "/m/06ntj": ("Sports", "17"),
    "/m/0bzvm2": ("Gaming", "20"),
    "/m/025zzc": ("Action game", "20"),
    "/m/02ntfj": ("Action-adventure game", "20"),
    "/m/0403l3g": ("Role-playing video game", "20"),
}


def _extract_channel_category(info: dict | None) -> tuple[str, str]:
    """Derive a ``(category_name, category_id)`` pair from channel ``topicDetails``."""
    if not info:
        return ("General", "0")
    topic_ids = (
        info.get("topicDetails", {}).get("topicIds", [])
        + info.get("topicDetails", {}).get("topicCategories", [])
    )
    for tid in topic_ids:
        path = tid.split("wikipedia.org/wiki/")[-1] if "wikipedia" in tid else tid
        if path in _TOPIC_CATEGORY_MAP:
            return _TOPIC_CATEGORY_MAP[path]
        for _key, (cname, cid) in _TOPIC_CATEGORY_MAP.items():
            if cname.lower().replace(" ", "_") in path.lower():
                return (cname, cid)
    return ("General", "0")


def _channel_info(youtube_service, account_index: int) -> dict | None:
    """Fetch channel info (snippet, statistics, contentDetails, topicDetails,
    brandingSettings) for the authenticated user on *account_index*."""
    try:
        resp = youtube_service.channels().list(
            part="snippet,statistics,contentDetails,topicDetails,brandingSettings",
            mine=True,
        ).execute()
        items = resp.get("items", [])
        if not items:
            return None
        return items[0]
    except HttpError as exc:
        logger.error("channels().list failed for account %d: %s", account_index, exc)
        return None


_STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "your", "our", "you",
    "are", "was", "have", "has", "will", "not", "all", "can", "more", "about",
    "into", "new", "best", "top", "how", "what", "why", "who", "when", "where",
    "video", "videos", "channel", "youtube", "subscribe", "like", "share",
    "comment", "welcome", "official", "watch", "please", "thank", "thanks",
    "http", "https", "www", "com", "shorts", "short", "story",
}


def _parse_channel_keywords(raw_keywords: str) -> list[str]:
    """Parse YouTube's ``brandingSettings.channel.keywords`` string into terms."""
    if not raw_keywords:
        return []
    # Quoted multi-word tags or bare words
    tokens = re.findall(r'"([^"]+)"|(\S+)', raw_keywords)
    results = []
    for quoted, bare in tokens:
        kw = (quoted or bare).strip()
        if len(kw) >= 2 and kw.lower() not in _STOP_WORDS:
            results.append(kw)
    return results


def _extract_meaningful_terms(text: str, limit: int = 8) -> list[str]:
    """Extract meaningful Unicode/ASCII keywords from a channel description or title."""
    if not text:
        return []
    cleaned = re.sub(r"https?://\S+", " ", text)
    # Match Unicode word sequences (supports Kannada, Hindi, English, etc.)
    words = re.findall(r"[^\s\W_]{3,}", cleaned, flags=re.UNICODE)
    seen: list[str] = []
    for w in words:
        lw = w.lower()
        if lw in _STOP_WORDS or lw.isdigit():
            continue
        if lw not in [s.lower() for s in seen]:
            seen.append(w)
        if len(seen) >= limit:
            break
    return seen


def _fetch_uploads_metadata(yt, info: dict, max_items: int = 12) -> list[dict]:
    """Fetch recent uploads metadata (including tags) via the uploads playlist
    (costs only ~2 quota units instead of 100 for search)."""
    uploads_pl = (
        info.get("contentDetails", {})
        .get("relatedPlaylists", {})
        .get("uploads")
    )
    if not uploads_pl:
        return []
    try:
        pl_resp = yt.playlistItems().list(
            part="contentDetails",
            playlistId=uploads_pl,
            maxResults=max_items,
        ).execute()
        vid_ids = [
            item["contentDetails"]["videoId"]
            for item in pl_resp.get("items", [])
            if item.get("contentDetails", {}).get("videoId")
        ]
        if not vid_ids:
            return []
        vids_resp = yt.videos().list(
            part="snippet,statistics,contentDetails",
            id=",".join(vid_ids),
        ).execute()
        return vids_resp.get("items", [])
    except HttpError as exc:
        logger.warning("Failed to fetch uploads metadata: %s", exc)
        return []


def _get_channel_niche_intel(yt, info: dict, account_index: int, days: int = 28) -> dict:
    """Build and cache niche intelligence for a channel using its description,
    branding keywords, and upload tags to discover relevant community trending
    videos and niche competitors over the requested *days* window."""
    cache_k = cache_key("niche_intel", account_index, str(days))
    if cache_k in _cache:
        return _cache[cache_k][0]

    channel_id = info.get("id", "")
    snippet = info.get("snippet", {})
    stats = info.get("statistics", {})
    channel_name = snippet.get("title", f"Channel {account_index + 1}")
    description = snippet.get("description", "") or ""
    country = snippet.get("country") or CONFIG.get("region_code", "US")
    category_name, category_id = _extract_channel_category(info)

    channel_keywords = _parse_channel_keywords(
        info.get("brandingSettings", {}).get("channel", {}).get("keywords", "")
    )
    uploads = _fetch_uploads_metadata(yt, info, max_items=12)

    # Collect & rank video tags across recent uploads
    tag_counts: dict[str, int] = {}
    upload_titles: list[str] = []
    upload_cat_counts: dict[str, int] = {}
    for v in uploads:
        v_snip = v.get("snippet", {})
        if v_snip.get("title"):
            upload_titles.append(v_snip["title"])
        cat_id = v_snip.get("categoryId")
        if cat_id:
            upload_cat_counts[cat_id] = upload_cat_counts.get(cat_id, 0) + 1
        for tag in v_snip.get("tags", []):
            t = tag.strip()
            if len(t) >= 2:
                tag_counts[t] = tag_counts.get(t, 0) + 1

    sorted_video_tags = [
        tag for tag, _ in sorted(tag_counts.items(), key=lambda kv: kv[1], reverse=True)
    ]

    desc_terms = _extract_meaningful_terms(description, limit=8)
    title_terms = _extract_meaningful_terms(" ".join(upload_titles[:6]), limit=8)

    # Combine unique channel tags (channel keywords + video tags + description terms)
    combined_tags: list[str] = []
    for t in channel_keywords + sorted_video_tags + desc_terms + title_terms:
        if t.lower() not in [x.lower() for x in combined_tags]:
            combined_tags.append(t)
        if len(combined_tags) >= 12:
            break

    # Build targeted search query from channel keywords / video tags / description
    query_parts: list[str] = []
    for candidate in (sorted_video_tags[:3] or channel_keywords[:3] or desc_terms[:3] or title_terms[:3]):
        if candidate not in query_parts:
            query_parts.append(candidate)
    if not query_parts:
        query_parts = [channel_name]
    niche_query = " ".join(query_parts[:3])

    # Search global YouTube for trending videos in this exact niche, prioritizing the selected date window
    community_videos: list[dict] = []
    seen_vid_ids: set[str] = set()
    window_cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    lookback_windows: list = [days]
    for fallback_d in (45, 180, None):
        if fallback_d is None or fallback_d > days:
            lookback_windows.append(fallback_d)

    for lookback_days in lookback_windows:
        if len(community_videos) >= 6:
            break
        try:
            search_kwargs = {
                "part": "snippet",
                "q": niche_query,
                "type": "video",
                "order": "viewCount",
                "maxResults": 25,
            }
            if country:
                search_kwargs["regionCode"] = country
            if lookback_days is not None:
                after_dt = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")
                search_kwargs["publishedAfter"] = after_dt
            s_resp = yt.search().list(**search_kwargs).execute()
            batch_ids = [
                it["id"]["videoId"]
                for it in s_resp.get("items", [])
                if it.get("id", {}).get("videoId") and it["id"]["videoId"] not in seen_vid_ids
            ]
            if not batch_ids:
                continue
            seen_vid_ids.update(batch_ids)
            v_resp = yt.videos().list(
                part="snippet,statistics,contentDetails",
                id=",".join(batch_ids),
            ).execute()
            for v in v_resp.get("items", []):
                v_snip = v.get("snippet", {})
                if v_snip.get("channelId") == channel_id:
                    continue
                v_stats = v.get("statistics", {})
                dur_str = v.get("contentDetails", {}).get("duration", "PT0S")
                desc_str = v_snip.get("description", "") or ""
                pub_raw = v_snip.get("publishedAt") or ""
                in_win = False
                if pub_raw:
                    try:
                        pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                        in_win = pub_dt >= window_cutoff
                    except ValueError:
                        pass
                community_videos.append({
                    "videoId": v["id"],
                    "title": v_snip.get("title", ""),
                    "channelId": v_snip.get("channelId", ""),
                    "channelTitle": v_snip.get("channelTitle", ""),
                    "views": int(v_stats.get("viewCount", 0)),
                    "likes": int(v_stats.get("likeCount", 0)),
                    "comments": int(v_stats.get("commentCount", 0)),
                    "thumbnail": v_snip.get("thumbnails", {}).get("medium", {}).get("url"),
                    "publishedAt": pub_raw,
                    "in_window": in_win,
                    "tags": v_snip.get("tags", [])[:15],
                    "tag_count": len(v_snip.get("tags", [])),
                    "description_len": len(desc_str),
                    "hashtag_count": len(re.findall(r"#\w+", desc_str)),
                    "duration_secs": _parse_iso8601_duration(dur_str),
                    "type": "short" if _is_short(dur_str) else "video",
                })
        except HttpError as exc:
            logger.warning("Niche search failed for account %d (%s): %s", account_index, niche_query, exc)
            break

    community_videos.sort(key=lambda x: (1 if x.get("in_window") else 0, x["views"]), reverse=True)
    community_videos = community_videos[:20]

    # Collect trending tags from community hits
    community_tag_counts: dict[str, int] = {}
    for cv in community_videos:
        for t in cv.get("tags", []):
            clean = t.strip()
            if len(clean) >= 2:
                community_tag_counts[clean] = community_tag_counts.get(clean, 0) + 1
    trending_tags = [
        t for t, _ in sorted(community_tag_counts.items(), key=lambda kv: kv[1], reverse=True)
    ][:6]

    # Discover & hydrate competitor channels from community trending videos
    competitors: list[dict] = []
    comp_top_video: dict[str, dict] = {}
    for cv in community_videos:
        cid = cv.get("channelId")
        if cid and cid not in comp_top_video:
            comp_top_video[cid] = cv

    comp_ids = list(comp_top_video.keys())[:5]
    if comp_ids:
        try:
            c_resp = yt.channels().list(
                part="snippet,statistics",
                id=",".join(comp_ids),
            ).execute()
            for ch in c_resp.get("items", []):
                ch_stats = ch.get("statistics", {})
                ch_subs = int(ch_stats.get("subscriberCount", 0))
                ch_views = int(ch_stats.get("viewCount", 0))
                ch_vids = int(ch_stats.get("videoCount", 0))
                avg_v = int(ch_views / ch_vids) if ch_vids > 0 else 0
                cid = ch["id"]
                competitors.append({
                    "channel_id": cid,
                    "title": ch.get("snippet", {}).get("title", ""),
                    "thumbnail": ch.get("snippet", {}).get("thumbnails", {}).get("default", {}).get("url"),
                    "subscribers": ch_subs,
                    "views": ch_views,
                    "video_count": ch_vids,
                    "avg_views_per_video": avg_v,
                    "top_trending_video": comp_top_video.get(cid),
                })
            competitors.sort(key=lambda c: c["subscribers"], reverse=True)
        except HttpError as exc:
            logger.warning("Competitor channel hydration failed: %s", exc)

    # Derive readable niche label
    if category_name == "General" and combined_tags:
        niche_label = " · ".join(combined_tags[:2])
    else:
        niche_label = category_name

    # Build actionable next-video ideas combining channel tags + community winners (at least 10)
    next_video_ideas = _build_next_video_ideas(
        combined_tags=combined_tags,
        niche_label=niche_label,
        community_videos=community_videos,
        seed=0,
        limit=12,
    )

    def _fmt_dur(secs: float) -> str:
        s = int(round(secs))
        if s <= 0:
            return "—"
        m, rem = divmod(s, 60)
        return f"{m}m {rem}s" if m else f"{rem}s"

    # Compute concrete competitor differences (yours vs top niche competitors)
    competitor_differences: list[dict] = []
    if community_videos:
        # 1. Duration & Format
        own_durs = [
            _parse_iso8601_duration(u.get("contentDetails", {}).get("duration", "PT0S"))
            for u in uploads
        ]
        own_avg_dur = (sum(own_durs) / len(own_durs)) if own_durs else 0
        own_shorts_pct = (
            round(100 * sum(1 for d in own_durs if d <= 60) / len(own_durs))
            if own_durs else 0
        )

        comp_durs = [cv.get("duration_secs", 0) for cv in community_videos if cv.get("duration_secs", 0) > 0]
        comp_avg_dur = (sum(comp_durs) / len(comp_durs)) if comp_durs else 0
        comp_shorts_pct = round(100 * sum(1 for cv in community_videos if cv.get("type") == "short") / len(community_videos))

        if comp_avg_dur > own_avg_dur * 1.5 and comp_avg_dur >= 240:
            dur_advice = (
                f"Top competitors average {_fmt_dur(comp_avg_dur)} per video — bundle 2–3 episodes into longer compilations "
                f"or deeper stories to capture higher session watch time."
            )
        elif comp_shorts_pct - own_shorts_pct >= 20:
            dur_advice = (
                f"{comp_shorts_pct}% of top niche hits are Shorts (≤60s). Cut 30–50s vertical highlight Shorts from your videos "
                f"to drive new subscribers via the Shorts feed."
            )
        elif own_avg_dur > comp_avg_dur * 1.5 and own_avg_dur > 0:
            dur_advice = (
                f"Competitors get higher velocity with tighter {_fmt_dur(comp_avg_dur)} edits — test a faster hook in the first 15s "
                f"and tighter pacing."
            )
        else:
            dur_advice = (
                f"Pair {_fmt_dur(comp_avg_dur)} main uploads with 1–2 weekly Shorts to maximize both search and Shorts discovery."
            )

        competitor_differences.append({
            "category": "Video Length & Format",
            "impact": "High",
            "yours": f"{_fmt_dur(own_avg_dur)} avg ({own_shorts_pct}% Shorts)" if own_durs else "No uploads yet",
            "competitors": f"{_fmt_dur(comp_avg_dur)} avg ({comp_shorts_pct}% Shorts)",
            "suggestion": dur_advice,
        })

        # 2. Title & Hook Patterns
        own_titles = [u.get("snippet", {}).get("title", "") for u in uploads if u.get("snippet", {}).get("title")]
        comp_titles = [cv.get("title", "") for cv in community_videos if cv.get("title")]

        def _title_stats(tlist: list[str]) -> tuple[int, int, int]:
            if not tlist:
                return (0, 0, 0)
            avg_len = round(sum(len(t) for t in tlist) / len(tlist))
            num_pct = round(100 * sum(1 for t in tlist if re.search(r"\b\d+\b", t)) / len(tlist))
            hook_pct = round(100 * sum(
                1 for t in tlist
                if any(k in t.lower() for k in ("vs", "top", "best", "compilation", "habits", "secret", "why", "how", "|", "!"))
            ) / len(tlist))
            return (avg_len, num_pct, hook_pct)

        own_tlen, own_num_pct, own_hook_pct = _title_stats(own_titles)
        comp_tlen, comp_num_pct, comp_hook_pct = _title_stats(comp_titles)
        title_advice_parts = []
        if comp_num_pct > own_num_pct:
            title_advice_parts.append(f"{comp_num_pct}% of winning competitor titles use numbers/lists (e.g. '5 Habits', 'Top 10')")
        if comp_hook_pct > own_hook_pct:
            title_advice_parts.append(f"{comp_hook_pct}% use contrast/curiosity hooks ('vs', 'Best', '|')")
        if not title_advice_parts:
            title_advice_parts.append("Test A/B title variations combining clear curiosity hooks + primary search keywords early in the title")
        competitor_differences.append({
            "category": "Title & Hook Style",
            "impact": "High",
            "yours": f"{own_tlen} chars avg · {own_num_pct}% numbered",
            "competitors": f"{comp_tlen} chars avg · {comp_num_pct}% numbered · {comp_hook_pct}% hook words",
            "suggestion": ". ".join(title_advice_parts) + ".",
        })

        # 3. Tags, Descriptions & Hashtags SEO
        own_tag_avg = round(sum(len(u.get("snippet", {}).get("tags", [])) for u in uploads) / len(uploads), 1) if uploads else 0
        own_desc_avg = round(sum(len(u.get("snippet", {}).get("description", "") or "") for u in uploads) / len(uploads)) if uploads else 0
        own_hash_avg = round(sum(len(re.findall(r"#\w+", u.get("snippet", {}).get("description", "") or "")) for u in uploads) / len(uploads), 1) if uploads else 0

        comp_tag_avg = round(sum(cv.get("tag_count", 0) for cv in community_videos) / len(community_videos), 1)
        comp_desc_avg = round(sum(cv.get("description_len", 0) for cv in community_videos) / len(community_videos))
        comp_hash_avg = round(sum(cv.get("hashtag_count", 0) for cv in community_videos) / len(community_videos), 1)

        seo_actions = []
        if comp_tag_avg > own_tag_avg + 1:
            seo_actions.append(f"increase video tags from ~{own_tag_avg} toward {comp_tag_avg} targeted niche tags")
        if comp_hash_avg > own_hash_avg:
            target_tags_hash = min(8, max(3, round(comp_hash_avg)))
            seo_actions.append(f"include {target_tags_hash} focused hashtags in your description")
        if comp_desc_avg > own_desc_avg + 80:
            seo_actions.append(f"write richer {comp_desc_avg}+ char descriptions with story keywords and related video links")
        if not seo_actions:
            seo_actions.append("keep refreshing tags with rising search phrases from Competitor Tags above")
        competitor_differences.append({
            "category": "Tags & Description SEO",
            "impact": "Medium",
            "yours": f"{own_tag_avg} tags · {own_hash_avg} hashtags · {own_desc_avg} chars desc",
            "competitors": f"{comp_tag_avg} tags · {comp_hash_avg} hashtags · {comp_desc_avg} chars desc",
            "suggestion": "To match top search ranking: " + ", and ".join(seo_actions) + ".",
        })

        # 4. Upload Library & Consistency
        own_vcount = int(stats.get("videoCount", 0))
        comp_vcounts = [c.get("video_count", 0) for c in competitors if c.get("video_count", 0) > 0]
        comp_avg_vcount = int(sum(comp_vcounts) / len(comp_vcounts)) if comp_vcounts else 0
        if comp_avg_vcount > own_vcount * 2:
            cadence_advice = (
                f"Top niche channels have built large libraries ({comp_avg_vcount:,} avg videos) that feed YouTube's session recommendations. "
                f"Aim for a steady 2–3 uploads/week and group related episodes into playlists."
            )
        else:
            cadence_advice = "Maintain a predictable weekly upload schedule and link videos into topic playlists to boost binge sessions."
        competitor_differences.append({
            "category": "Upload Volume & Playlists",
            "impact": "High",
            "yours": f"{own_vcount:,} videos",
            "competitors": f"{comp_avg_vcount:,} videos avg" if comp_avg_vcount else "Active niche creators",
            "suggestion": cadence_advice,
        })

        # 5. Engagement & Audience Interaction
        own_eng_rates = [
            100.0 * (int(u.get("statistics", {}).get("likeCount", 0)) + int(u.get("statistics", {}).get("commentCount", 0))) / int(u["statistics"]["viewCount"])
            for u in uploads
            if int(u.get("statistics", {}).get("viewCount", 0)) > 0
        ]
        comp_eng_rates = [
            100.0 * (cv.get("likes", 0) + cv.get("comments", 0)) / cv["views"]
            for cv in community_videos
            if cv.get("views", 0) > 0
        ]
        own_eng = round(sum(own_eng_rates) / len(own_eng_rates), 2) if own_eng_rates else 0.0
        comp_eng = round(sum(comp_eng_rates) / len(comp_eng_rates), 2) if comp_eng_rates else 0.0
        own_comments_zero = all(int(u.get("statistics", {}).get("commentCount", 0)) == 0 for u in uploads) if uploads else False

        if own_comments_zero:
            eng_advice = (
                "Comments appear disabled/zero (common on Made-for-Kids channels). Focus on verbal 'Like & Subscribe' cues, "
                "high-contrast thumbnails, and End-Screen playlist cards to drive repeat views."
            )
        elif comp_eng > own_eng:
            eng_advice = (
                f"Competitors see {comp_eng}% engagement vs your {own_eng}% — add a pinned question comment and a mid-video Like prompt."
            )
        else:
            eng_advice = (
                f"Your engagement rate ({own_eng}%) is strong vs competitors ({comp_eng}%) — focus on higher CTR thumbnails to scale impressions."
            )
        competitor_differences.append({
            "category": "Engagement & Packaging",
            "impact": "Medium",
            "yours": f"{own_eng}% engagement rate",
            "competitors": f"{comp_eng}% engagement rate",
            "suggestion": eng_advice,
        })

    intel = {
        "channel_index": account_index,
        "channel_id": channel_id,
        "channel_name": channel_name,
        "channel_thumbnail": snippet.get("thumbnails", {}).get("default", {}).get("url"),
        "channel_subscribers": int(stats.get("subscriberCount", 0)),
        "channel_views": int(stats.get("viewCount", 0)),
        "channel_video_count": int(stats.get("videoCount", 0)),
        "category": niche_label,
        "description_excerpt": (description[:180] + "…") if len(description) > 180 else description,
        "channel_tags": combined_tags[:8],
        "niche_query": niche_query,
        "trending_tags": trending_tags or combined_tags[:4],
        "community_videos": community_videos,
        "competitors": competitors,
        "competitor_differences": competitor_differences,
        "next_video_ideas": next_video_ideas,
    }
    _cache[cache_k] = (intel, 200)
    return intel


def _parse_google_error(exc: HttpError) -> tuple[str, str]:
    """Extract ``(reason, message)`` from a Google API ``HttpError``."""
    reason = ""
    message = str(exc)
    try:
        payload = json.loads(exc.content.decode("utf-8")) if exc.content else {}
        err = payload.get("error", {})
        if isinstance(err, dict):
            message = err.get("message", message)
            errors = err.get("errors", [])
            if errors and isinstance(errors, list):
                reason = errors[0].get("reason", "")
    except Exception:
        pass
    return reason, message


def _api_error_response(exc: Exception, account_index: int | None = None):
    """Translate common Google API / auth errors into a JSON response tuple."""
    if isinstance(exc, PermissionError):
        return jsonify({"error": str(exc), "reauth": True}), 401
    if isinstance(exc, HttpError):
        status = exc.resp.status
        reason, message = _parse_google_error(exc)
        if status == 403:
            if reason in ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"):
                friendly = "YouTube API daily quota exceeded. Data will refresh when quota resets."
            elif reason == "accessNotConfigured":
                friendly = "YouTube Analytics API (or Data API) is not enabled in your Google Cloud project."
            elif reason in ("insufficientPermissions", "forbidden"):
                friendly = (
                    "Permission denied by YouTube API (missing scope or channel Analytics access). "
                    "Try reconnecting the account."
                )
            else:
                friendly = f"YouTube API 403 ({reason or 'forbidden'}): {message}"
            return jsonify({
                "error": friendly,
                "reason": reason or "forbidden",
                "details": message,
            }), 403
        if status == 401:
            msg = "Authentication expired."
            if account_index is not None:
                msg += f" Please re-authenticate account {account_index}."
            return jsonify({"error": msg, "reauth": True}), 401
        return jsonify({"error": message}), status
    logger.exception("Unexpected error")
    return jsonify({"error": "Internal server error"}), 500


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("dashboard.html")


# ---------------------------------------------------------------------------
# Routes — Auth
# ---------------------------------------------------------------------------

def _channel_thumbnail(snippet: dict) -> str | None:
    """Return the sharpest available YouTube channel avatar URL from *snippet*."""
    thumbs = snippet.get("thumbnails", {}) if snippet else {}
    for key in ("medium", "high", "default"):
        url = thumbs.get(key, {}).get("url")
        if url:
            return url
    return None


@app.route("/api/status")
def api_status():
    """Return authentication status, channel presence, and creator profile."""
    accounts = []
    for i in range(MAX_ACCOUNTS):
        acct_cfg = _get_account_config(i)
        entry: dict = {
            "index": i,
            "name": acct_cfg.get("name", f"Channel {i + 1}"),
            "label": _get_account_label(i),
            "authenticated": False,
            "has_channel": False,
            "status_message": None,
            "channel_id": None,
            "channel_title": None,
            "thumbnail": None,
            "subscriber_count": None,
            "video_count": None,
            "avatar_letter": acct_cfg.get("avatar_letter", str(i + 1)),
            "colors": {
                "from": acct_cfg.get("color_from", CHANNEL_COLORS[i % len(CHANNEL_COLORS)]["from"]),
                "to": acct_cfg.get("color_to", CHANNEL_COLORS[i % len(CHANNEL_COLORS)]["to"]),
            },
        }
        creds = _ensure_valid_credentials(i)
        if creds is not None:
            entry["authenticated"] = True
            try:
                yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
                info = _channel_info(yt, i)
                if info:
                    snippet = info.get("snippet", {})
                    stats = info.get("statistics", {})
                    title = snippet.get("title")
                    entry["has_channel"] = True
                    entry["channel_id"] = info.get("id")
                    entry["channel_title"] = title
                    entry["thumbnail"] = _channel_thumbnail(snippet)
                    entry["subscriber_count"] = int(stats.get("subscriberCount", 0))
                    entry["video_count"] = int(stats.get("videoCount", 0))
                    if title:
                        entry["avatar_letter"] = title[0].upper()
                else:
                    entry["has_channel"] = False
                    entry["status_message"] = "Not able to find any YouTube channel in this email ID."
            except Exception as exc:
                logger.warning("Could not fetch channel info for account %d: %s", i, exc)
                entry["status_message"] = "Could not retrieve channel details."
        accounts.append(entry)
    return jsonify({
        "accounts": accounts,
        "max_accounts": MAX_ACCOUNTS,
        "creator_name": CONFIG.get("creator_name", "Creator"),
        "theme_color": CONFIG.get("theme_color", "crimson"),
        "color_mode": CONFIG.get("color_mode", "dark"),
    })


@app.route("/api/auth/start/<int:account_index>")
def auth_start(account_index: int):
    """Initiate the OAuth 2.0 authorization flow for *account_index*.

    Uses ``prompt="select_account consent"`` so Google prompts both for the
    Google login and for the specific YouTube Brand Account / channel when an
    email manages multiple channels.
    """
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": f"Invalid account index. Must be 0–{MAX_ACCOUNTS - 1}."}), 400

    if not CLIENT_SECRET_PATH.exists():
        return jsonify({"error": "client_secret.json not found. Please configure OAuth credentials."}), 500

    session["oauth_account_index"] = account_index

    flow = Flow.from_client_secrets_file(
        str(CLIENT_SECRET_PATH),
        scopes=SCOPES,
        redirect_uri=url_for("auth_callback", _external=True),
    )
    authorization_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="select_account consent",
    )
    session["oauth_state"] = state
    logger.info("OAuth flow started for account %d", account_index)
    return redirect(authorization_url)


def _invalidate_caches() -> None:
    """Clear all in-memory API caches when connected accounts or tokens change."""
    _cache.clear()


@app.route("/api/auth/callback")
def auth_callback():
    """Handle the OAuth 2.0 callback from Google.

    Exchanges the authorization code for tokens and persists them on disk.
    """
    account_index = session.get("oauth_account_index")
    if account_index is None:
        return jsonify({"error": "No account index in session. Start the auth flow first."}), 400

    try:
        flow = Flow.from_client_secrets_file(
            str(CLIENT_SECRET_PATH),
            scopes=SCOPES,
            redirect_uri=url_for("auth_callback", _external=True),
            state=session.get("oauth_state"),
        )
        flow.fetch_token(authorization_response=request.url)
        creds = flow.credentials
        _save_credentials(account_index, creds)
        logger.info("OAuth callback completed for account %d", account_index)
        _invalidate_caches()
        return redirect("/")
    except Exception as exc:
        logger.exception("OAuth callback failed for account %d", account_index)
        return jsonify({"error": f"Authentication failed: {exc}"}), 500


@app.route("/api/auth/logout/<int:account_index>")
def auth_logout(account_index: int):
    """Delete stored credentials for *account_index*."""
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": f"Invalid account index. Must be 0–{MAX_ACCOUNTS - 1}."}), 400

    path = _token_path(account_index)
    if path.exists():
        path.unlink()
        logger.info("Token deleted for account %d", account_index)
    _invalidate_caches()
    return jsonify({"success": True, "message": f"Account {account_index} logged out."})


# ---------------------------------------------------------------------------
# Routes — Data
# ---------------------------------------------------------------------------

def _fetch_channel_videos(yt, info: dict, order: str = "viewCount", max_res: int = 10) -> list[dict]:
    """Fetch a channel's videos via its ``uploads`` playlist (~2 quota units
    instead of 100 for ``search().list``) and sort locally by *order*."""
    raw_items = _fetch_uploads_metadata(yt, info, max_items=50)
    results = []
    for v in raw_items:
        duration_str = v.get("contentDetails", {}).get("duration", "PT0S")
        results.append({
            "title": v["snippet"]["title"],
            "views": int(v["statistics"].get("viewCount", 0)),
            "likes": int(v["statistics"].get("likeCount", 0)),
            "comments": int(v["statistics"].get("commentCount", 0)),
            "thumbnail": v["snippet"]["thumbnails"].get("medium", {}).get("url"),
            "videoId": v["id"],
            "publishedAt": v["snippet"].get("publishedAt"),
            "duration": duration_str,
            "type": "short" if _is_short(duration_str) else "video",
        })
    if order == "viewCount":
        results.sort(key=lambda x: x["views"], reverse=True)
    else:
        results.sort(key=lambda x: x.get("publishedAt") or "", reverse=True)
    return results[:max_res]


@app.route("/api/overview")
@cached("overview")
def api_overview():
    """Aggregated stats across all authenticated channels.

    Supports ``?days=7|28|90`` query parameter.
    """
    days = max(7, min(365, request.args.get("days", default=CONFIG.get("analytics_days", 28), type=int)))
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    total_videos = 0
    total_subscribers = 0
    total_views = 0
    total_revenue = 0.0
    total_watch_time = 0
    ctr_values: list[float] = []
    trending_count = 0
    channels = []

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
        except PermissionError:
            continue

        info = _channel_info(yt, i)
        if info is None:
            continue

        snippet = info.get("snippet", {})
        stats = info.get("statistics", {})
        category_name, _ = _extract_channel_category(info)
        acct_cfg = _get_account_config(i)

        view_count = int(stats.get("viewCount", 0))
        sub_count = int(stats.get("subscriberCount", 0))
        vid_count = int(stats.get("videoCount", 0))

        total_views += view_count
        total_subscribers += sub_count
        total_videos += vid_count

        title = snippet.get("title", "")
        avatar_letter = title[0].upper() if title else acct_cfg.get("avatar_letter", "?")

        top_videos = _fetch_channel_videos(yt, info, "viewCount", 5)
        top_video = top_videos[0] if top_videos else None

        # Fetch analytics for watch time, daily heatmap, weekly sparkline, revenue & CTR
        ch_watch_time = 0
        ch_revenue = 0.0
        ch_ctr = 0.0
        daily_views = [0] * 7  # Mon..Sun
        weekly_views = [0] * 7

        try:
            yta = get_analytics_service(i)
            daily_resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_str,
                endDate=end_str,
                dimensions="day",
                metrics="views,estimatedMinutesWatched",
                sort="day",
            ).execute()
            d_headers = [h["name"] for h in daily_resp.get("columnHeaders", [])]
            d_rows = daily_resp.get("rows", [])
            if d_rows:
                day_idx = d_headers.index("day")
                views_idx = d_headers.index("views")
                watch_idx = d_headers.index("estimatedMinutesWatched")

                ch_watch_time = int(sum(r[watch_idx] for r in d_rows))
                total_watch_time += ch_watch_time

                # Aggregate views by weekday (0=Mon .. 6=Sun)
                weekday_totals = [0] * 7
                weekday_counts = [0] * 7
                for r in d_rows:
                    wd = datetime.strptime(r[day_idx], "%Y-%m-%d").weekday()
                    weekday_totals[wd] += int(r[views_idx])
                    weekday_counts[wd] += 1
                daily_views = [
                    int(weekday_totals[d] / weekday_counts[d]) if weekday_counts[d] else 0
                    for d in range(7)
                ]

                # Split daily rows into 7 equal buckets for the sparkline
                bucket_size = max(1, len(d_rows) // 7)
                for b in range(7):
                    chunk = d_rows[b * bucket_size: (b + 1) * bucket_size] if b < 6 else d_rows[b * bucket_size:]
                    weekly_views[b] = int(sum(r[views_idx] for r in chunk))
        except Exception as exc:
            logger.warning("Overview analytics query failed for account %d: %s", i, exc)

        # Fetch revenue & CTR gracefully (non-YPP accounts return 403)
        try:
            yta = get_analytics_service(i)
            rev_resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_str,
                endDate=end_str,
                metrics="estimatedRevenue,annotationClickThroughRate",
            ).execute()
            r_headers = [h["name"] for h in rev_resp.get("columnHeaders", [])]
            r_rows = rev_resp.get("rows", [])
            if r_rows:
                r_data = dict(zip(r_headers, r_rows[0]))
                ch_revenue = float(r_data.get("estimatedRevenue", 0) or 0)
                ch_ctr = float(r_data.get("annotationClickThroughRate", 0) or 0)
                total_revenue += ch_revenue
                if ch_ctr > 0:
                    ctr_values.append(ch_ctr)
        except Exception:
            pass

        ch_trending = len(top_videos)
        trending_count += ch_trending

        channels.append({
            "index": i,
            "name": title,
            "channel_title": title,
            "label": _get_account_label(i),
            "category": category_name,
            "channel_id": info.get("id"),
            "thumbnail": _channel_thumbnail(snippet),
            "views": view_count,
            "subscribers": sub_count,
            "video_count": vid_count,
            "watch_time": ch_watch_time,
            "revenue": ch_revenue,
            "ctr": ch_ctr,
            "trending": ch_trending,
            "daily_views": daily_views,
            "weekly_views": weekly_views,
            "top_videos": top_videos,
            "trending_videos": top_videos,
            "statistics": {
                "viewCount": str(view_count),
                "subscriberCount": str(sub_count),
                "videoCount": str(vid_count),
            },
            "colors": {
                "from": acct_cfg.get("color_from", CHANNEL_COLORS[i % len(CHANNEL_COLORS)]["from"]),
                "to": acct_cfg.get("color_to", CHANNEL_COLORS[i % len(CHANNEL_COLORS)]["to"]),
            },
            "avatar_letter": avatar_letter,
            "top_video": top_video,
        })

    avg_ctr = (sum(ctr_values) / len(ctr_values)) if ctr_values else 0.0

    return jsonify({
        "total_videos": total_videos,
        "total_subscribers": total_subscribers,
        "total_views": total_views,
        "total_revenue": total_revenue,
        "total_watch_time": total_watch_time,
        "avg_ctr": avg_ctr,
        "trending_count": trending_count,
        "channels": channels,
    })


@app.route("/api/channel/<int:account_index>/details")
@cached("channel_details", account_param="account_index")
def api_channel_details(account_index: int):
    """Detailed channel data including top videos, top shorts, and recent
    uploads for *account_index*.

    Videos with duration ≤ 60 s are classified as Shorts.
    """
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": "Invalid account index."}), 400

    try:
        yt = get_youtube_service(account_index)
    except PermissionError as exc:
        return _api_error_response(exc, account_index)

    info = _channel_info(yt, account_index)
    if info is None:
        return jsonify({
            "has_channel": False,
            "message": "Not able to find any YouTube channel in this email ID.",
            "channel": None,
            "top_videos": [],
            "top_shorts": [],
            "recent_videos": [],
        })

    snippet = info.get("snippet", {})
    stats = info.get("statistics", {})
    category_name, _ = _extract_channel_category(info)

    channel_data = {
        "title": snippet.get("title", ""),
        "category": category_name,
        "thumbnail": _channel_thumbnail(snippet),
        "views": int(stats.get("viewCount", 0)),
        "subscribers": int(stats.get("subscriberCount", 0)),
        "video_count": int(stats.get("videoCount", 0)),
        "snippet": snippet,
        "statistics": stats,
    }

    max_results = CONFIG.get("max_top_videos", 10)
    all_uploads = _fetch_channel_videos(yt, info, "viewCount", 50)
    top_videos = [v for v in all_uploads if v["type"] == "video"][:max_results]
    top_shorts = [v for v in all_uploads if v["type"] == "short"][:max_results]
    recent_videos = sorted(all_uploads, key=lambda x: x.get("publishedAt") or "", reverse=True)[:CONFIG.get("max_recent_videos", 10)]

    return jsonify({
        "has_channel": True,
        "channel": channel_data,
        "top_videos": top_videos,
        "top_shorts": top_shorts,
        "recent_videos": recent_videos,
    })


@app.route("/api/channel/<int:account_index>/analytics")
@cached("channel_analytics", account_param="account_index")
def api_channel_analytics(account_index: int):
    """YouTube Analytics data for *account_index* over the selected period
    (``?days=7|28|90``, default 28).

    Returns a summary row, 7-bucket weekly aggregation (with best/worst
    values), and best/worst performing videos.
    """
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": "Invalid account index."}), 400

    try:
        yta = get_analytics_service(account_index)
        yt = get_youtube_service(account_index)
    except PermissionError as exc:
        return _api_error_response(exc, account_index)

    days = max(7, min(365, request.args.get("days", default=CONFIG.get("analytics_days", 28), type=int)))
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)

    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    metrics = (
        "views,estimatedMinutesWatched,averageViewDuration,"
        "subscribersGained,subscribersLost,likes,comments,shares"
    )

    # --- Summary (no dimensions → single aggregate row) ---
    summary: dict = {}
    try:
        resp = yta.reports().query(
            ids="channel==MINE",
            startDate=start_str,
            endDate=end_str,
            metrics=metrics,
        ).execute()
        headers = [h["name"] for h in resp.get("columnHeaders", [])]
        rows = resp.get("rows", [])
        if rows:
            summary = dict(zip(headers, rows[0]))
    except HttpError as exc:
        reason, msg = _parse_google_error(exc)
        if exc.resp.status == 403 and reason in ("forbidden", "insufficientPermissions", ""):
            logger.warning("Analytics forbidden for account %d (%s); returning graceful fallback", account_index, msg)
            return jsonify({
                "analytics_available": False,
                "analytics_note": (
                    "YouTube Analytics access was denied for this account. "
                    "Click Reconnect and make sure you check ALL permission boxes "
                    "(including 'View YouTube Analytics reports'), or verify this Google login owns the channel."
                ),
                "summary": {},
                "weekly": [],
                "daily_views": [0] * 7,
                "best_videos": [],
                "worst_videos": [],
            })
        logger.error("Analytics summary query failed: %s", exc)
        return _api_error_response(exc, account_index)

    # Normalise summary field aliases expected by the frontend
    watch_mins = summary.get("estimatedMinutesWatched", 0)
    summary["watch_time"] = watch_mins
    summary["watchTime"] = watch_mins
    summary["subscribers"] = summary.get("subscribersGained", 0) - summary.get("subscribersLost", 0)

    # --- Daily data for weekday heatmap + 7-bucket weekly performance trends ---
    weekly: list[dict] = []
    daily_views: list[int] = [0] * 7
    try:
        daily_resp = yta.reports().query(
            ids="channel==MINE",
            startDate=start_str,
            endDate=end_str,
            dimensions="day",
            metrics="views,estimatedMinutesWatched,subscribersGained",
            sort="day",
        ).execute()
        daily_headers = [h["name"] for h in daily_resp.get("columnHeaders", [])]
        daily_rows = daily_resp.get("rows", [])

        if daily_rows:
            day_i = daily_headers.index("day")
            views_i = daily_headers.index("views")
            watch_i = daily_headers.index("estimatedMinutesWatched")
            subs_i = daily_headers.index("subscribersGained")

            # Weekday averages (0=Mon .. 6=Sun) for channel-specific heatmap
            wd_totals = [0] * 7
            wd_counts = [0] * 7
            for r in daily_rows:
                wd = datetime.strptime(r[day_i], "%Y-%m-%d").weekday()
                wd_totals[wd] += int(r[views_i])
                wd_counts[wd] += 1
            daily_views = [
                int(wd_totals[d] / wd_counts[d]) if wd_counts[d] else 0
                for d in range(7)
            ]

            num_buckets = 7
            bucket_size = max(1, len(daily_rows) // num_buckets)
            for w in range(num_buckets):
                bucket = (
                    daily_rows[w * bucket_size: (w + 1) * bucket_size]
                    if w < num_buckets - 1
                    else daily_rows[w * bucket_size:]
                )
                if not bucket:
                    continue
                day_views = [int(r[views_i]) for r in bucket]
                w_views = sum(day_views)
                w_watch = sum(int(r[watch_i]) for r in bucket)
                w_subs = sum(int(r[subs_i]) for r in bucket)
                weekly.append({
                    "week": f"P{w + 1}",
                    "startDate": bucket[0][day_i],
                    "endDate": bucket[-1][day_i],
                    "views": w_views,
                    "best": max(day_views),
                    "worst": min(day_views),
                    "watchTime": w_watch,
                    "subsGained": w_subs,
                })
    except HttpError as exc:
        logger.warning("Analytics daily query failed (weekly agg skipped): %s", exc)

    # --- Best & worst videos (YouTube Analytics only supports sort="-views") ---
    def _fetch_ranked_videos() -> list[dict]:
        """Fetch video-level analytics sorted descending by views and enrich with metadata."""
        try:
            vr = yta.reports().query(
                ids="channel==MINE",
                startDate=start_str,
                endDate=end_str,
                dimensions="video",
                metrics="views,estimatedMinutesWatched,annotationClickThroughRate",
                sort="-views",
                maxResults=50,
            ).execute()
        except HttpError:
            try:
                vr = yta.reports().query(
                    ids="channel==MINE",
                    startDate=start_str,
                    endDate=end_str,
                    dimensions="video",
                    metrics="views,estimatedMinutesWatched",
                    sort="-views",
                    maxResults=50,
                ).execute()
            except HttpError as inner_exc:
                logger.warning("Video ranking query failed: %s", inner_exc)
                return []

        vr_headers = [h["name"] for h in vr.get("columnHeaders", [])]
        raw_rows = [dict(zip(vr_headers, row)) for row in vr.get("rows", [])]
        video_ids = [r.get("video", "") for r in raw_rows if r.get("video")]

        meta_map: dict[str, dict] = {}
        if video_ids:
            try:
                v_resp = yt.videos().list(part="snippet,statistics", id=",".join(video_ids[:50])).execute()
                for v_item in v_resp.get("items", []):
                    meta_map[v_item["id"]] = v_item
            except HttpError:
                pass

        results = []
        for row_dict in raw_rows:
            video_id = row_dict.get("video", "")
            meta = meta_map.get(video_id, {})
            snippet = meta.get("snippet", {})
            title = snippet.get("title", video_id)
            thumbnail = snippet.get("thumbnails", {}).get("medium", {}).get("url")
            likes = int(meta.get("statistics", {}).get("likeCount", 0))
            comments = int(meta.get("statistics", {}).get("commentCount", 0))
            results.append({
                "videoId": video_id,
                "title": title,
                "thumbnail": thumbnail,
                "views": row_dict.get("views", 0),
                "likes": likes,
                "comments": comments,
                "watchTime": row_dict.get("estimatedMinutesWatched", 0),
                "ctr": row_dict.get("annotationClickThroughRate", 0),
            })
        return results

    ranked_videos = _fetch_ranked_videos()
    best_videos = ranked_videos[:6]
    worst_videos = list(reversed(ranked_videos[-6:])) if len(ranked_videos) > 1 else []

    return jsonify({
        "analytics_available": True,
        "summary": summary,
        "weekly": weekly,
        "daily_views": daily_views,
        "best_videos": best_videos,
        "worst_videos": worst_videos,
    })


@app.route("/api/channel/<int:account_index>/revenue")
@cached("channel_revenue", account_param="account_index")
def api_channel_revenue(account_index: int):
    """Revenue metrics for *account_index* over the selected period.

    Requires the ``yt-analytics-monetary.readonly`` scope and YouTube Partner
    Program eligibility. Non-monetised channels return zeroed metrics cleanly.
    """
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": "Invalid account index."}), 400

    try:
        yta = get_analytics_service(account_index)
    except PermissionError as exc:
        return _api_error_response(exc, account_index)

    days = max(7, min(365, request.args.get("days", default=CONFIG.get("analytics_days", 28), type=int)))
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)

    try:
        resp = yta.reports().query(
            ids="channel==MINE",
            startDate=start_date.isoformat(),
            endDate=end_date.isoformat(),
            metrics="estimatedRevenue,cpm,adImpressions,annotationClickThroughRate",
        ).execute()
    except HttpError:
        try:
            resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_date.isoformat(),
                endDate=end_date.isoformat(),
                metrics="estimatedRevenue,cpm,adImpressions",
            ).execute()
        except HttpError as exc:
            if exc.resp.status == 403:
                logger.info("Revenue unavailable for account %d (likely not in YPP): %s", account_index, exc)
                return jsonify({
                    "estimatedRevenue": 0,
                    "cpm": 0,
                    "impressions": 0,
                    "ctr": 0,
                    "monetized": False,
                })
            logger.error("Revenue query failed: %s", exc)
            return _api_error_response(exc, account_index)

    headers = [h["name"] for h in resp.get("columnHeaders", [])]
    rows = resp.get("rows", [])
    data = dict(zip(headers, rows[0])) if rows else {}

    return jsonify({
        "estimatedRevenue": data.get("estimatedRevenue", 0),
        "cpm": data.get("cpm", 0),
        "impressions": data.get("adImpressions", 0),
        "ctr": data.get("annotationClickThroughRate", 0),
        "monetized": True,
    })


# ---------------------------------------------------------------------------
# Routes — Trending & Suggestions
# ---------------------------------------------------------------------------

@app.route("/api/trending/<category_id>")
@cached("trending", account_param="category_id")
def api_trending(category_id: str):
    """Fetch the most popular YouTube videos in a given category for the
    configured region (default US).

    Does **not** require an authenticated account — uses an API-key-free
    service built from the first available credentials, or returns an error
    if none are authenticated.
    """
    # Use any available credentials to call the Data API
    yt = None
    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
            break
        except PermissionError:
            continue
    if yt is None:
        return jsonify({"error": "No authenticated accounts available to query trending."}), 401

    region = CONFIG.get("region_code", "US")
    max_results = CONFIG.get("max_trending", 10)

    try:
        resp = yt.videos().list(
            part="snippet,statistics",
            chart="mostPopular",
            regionCode=region,
            videoCategoryId=category_id,
            maxResults=max_results,
        ).execute()
    except HttpError as exc:
        return _api_error_response(exc)

    videos = []
    for item in resp.get("items", []):
        videos.append({
            "title": item["snippet"]["title"],
            "channelTitle": item["snippet"]["channelTitle"],
            "views": int(item["statistics"].get("viewCount", 0)),
            "thumbnail": item["snippet"]["thumbnails"].get("medium", {}).get("url"),
            "videoId": item["id"],
        })

    return jsonify({"videos": videos})


def _build_next_video_ideas(
    combined_tags: list[str],
    niche_label: str,
    community_videos: list[dict],
    seed: int = 0,
    limit: int = 10,
) -> list[dict]:
    """Generate *limit* (at least 10) next-video ideas pairing channel tags with
    trending community videos, rotated deterministically by *seed*."""
    import random

    core_tags = [t.lstrip("#").strip() for t in combined_tags if t.strip()] or [niche_label]
    pool = list(community_videos)
    if seed and pool:
        rng = random.Random(seed)
        rng.shuffle(pool)

    long_angles = [
        ("Deep Dive Story", "Long-form Video"),
        ("Part 2 / Sequel", "Long-form Video"),
        ("Top 5 Compilation", "Long-form Video"),
        ("Complete Moral Breakdown", "Long-form Video"),
        ("Extended Episode Cut", "Long-form Video"),
    ]
    short_angles = [
        ("60s Quick Highlight", "Short (≤60s)"),
        ("Kids Quiz & Moral Recap", "Short (≤60s)"),
        ("Visual Storytelling Cut", "Short (≤60s)"),
        ("30s Cliffhanger Hook", "Short (≤60s)"),
        ("Fast Fun Fact Snippet", "Short (≤60s)"),
    ]

    def _make_idea(cv, focus_tag: str, angle_label: str, fmt: str, use_suffix: bool) -> dict:
        clean_cv_tags = [t.lstrip("#").strip() for t in cv.get("tags", []) if t.strip()]
        merged_tags = list(dict.fromkeys(core_tags[:3] + clean_cv_tags[:3]))[:6]
        short_title = (cv["title"][:52] + "…") if len(cv["title"]) > 52 else cv["title"]
        prefix = f"{focus_tag} ({angle_label})" if use_suffix else focus_tag
        return {
            "idea_title": f"{prefix}: {short_title}",
            "inspired_by": cv["title"],
            "inspired_video_id": cv.get("videoId", ""),
            "inspired_thumbnail": cv.get("thumbnail", ""),
            "inspired_channel": cv.get("channelTitle", ""),
            "inspired_views": cv.get("views", 0),
            "format": fmt,
            "recommended_tags": merged_tags,
            "reason": (
                f"Pairs your tag '{focus_tag}' with a niche video getting "
                f"{cv.get('views', 0):,} views ({angle_label})."
            ),
        }

    total_needed = max(limit, 10)
    long_target = total_needed // 2
    short_target = total_needed - long_target

    long_ideas: list[dict] = []
    short_ideas: list[dict] = []

    if pool:
        long_pool = [v for v in pool if v.get("type") != "short"] or pool
        short_pool = [v for v in pool if v.get("type") == "short"] + [
            v for v in pool if v.get("type") != "short"
        ]
        for i in range(long_target):
            cv = long_pool[i % len(long_pool)]
            focus_tag = core_tags[(i + seed) % len(core_tags)]
            angle_label, fmt = long_angles[(i + seed) % len(long_angles)]
            long_ideas.append(_make_idea(cv, focus_tag, angle_label, fmt, i >= len(long_pool)))
        for i in range(short_target):
            cv = short_pool[i % len(short_pool)]
            focus_tag = core_tags[(i + seed + 1) % len(core_tags)]
            angle_label, fmt = short_angles[(i + seed) % len(short_angles)]
            short_ideas.append(_make_idea(cv, focus_tag, angle_label, fmt, i >= len(short_pool)))
    else:
        for i in range(long_target):
            focus_tag = core_tags[i % len(core_tags)]
            angle_label, fmt = long_angles[i % len(long_angles)]
            long_ideas.append({
                "idea_title": f"{focus_tag} — {angle_label} #{i + 1}",
                "inspired_by": "",
                "inspired_video_id": "",
                "inspired_thumbnail": "",
                "inspired_channel": "",
                "inspired_views": 0,
                "format": fmt,
                "recommended_tags": core_tags[:5],
                "reason": f"Built from your channel description & tag '{focus_tag}'.",
            })
        for i in range(short_target):
            focus_tag = core_tags[i % len(core_tags)]
            angle_label, fmt = short_angles[i % len(short_angles)]
            short_ideas.append({
                "idea_title": f"{focus_tag} — {angle_label} #{i + 1}",
                "inspired_by": "",
                "inspired_video_id": "",
                "inspired_thumbnail": "",
                "inspired_channel": "",
                "inspired_views": 0,
                "format": fmt,
                "recommended_tags": core_tags[:5],
                "reason": f"Built from your channel description & tag '{focus_tag}'.",
            })

    return (long_ideas + short_ideas)[:total_needed]


@app.route("/api/suggestions")
def api_suggestions():
    """Global YouTube community insights tailored to each channel's description,
    branding keywords, and video tags. Supports ``?refresh=1&seed=<int>``.
    """
    refresh = request.args.get("refresh", "0") == "1"
    seed = request.args.get("seed", default=0, type=int)
    if not refresh and seed == 0 and "suggestions_default" in _cache:
        payload, code = _cache["suggestions_default"]
        return jsonify(payload), code

    suggestions = []

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
        except PermissionError:
            continue

        info = _channel_info(yt, i)
        if info is None:
            continue

        intel = _get_channel_niche_intel(yt, info, i)
        community_videos = intel["community_videos"]
        channel_tags = intel["channel_tags"]
        ideas = _build_next_video_ideas(
            combined_tags=channel_tags or [intel["category"]],
            niche_label=intel["category"],
            community_videos=community_videos,
            seed=seed,
            limit=10,
        )

        if ideas and ideas[0].get("inspired_by"):
            lead = ideas[0]
            suggestion_text = (
                f"Based on your description & tags ({', '.join(channel_tags[:3]) or intel['category']}), "
                f"\"{lead['inspired_by']}\" by {lead['inspired_channel']} hit {lead['inspired_views']:,} views. "
                f"Next video idea: {lead['idea_title']} ({lead['format']})."
            )
        elif community_videos:
            top = community_videos[0]
            suggestion_text = (
                f"Community videos matching \"{intel['niche_query']}\" are led by "
                f"\"{top['title']}\" ({top['views']:,} views). Build a follow-up using your core tags."
            )
        else:
            suggestion_text = (
                f"Add descriptive keywords and video tags in YouTube Studio for {intel['channel_name']} "
                f"to unlock sharper niche community matching."
            )

        import random
        rotated_community = list(community_videos)
        if seed and rotated_community:
            random.Random(seed).shuffle(rotated_community)

        suggestions.append({
            "channel_name": intel["channel_name"],
            "channel_index": i,
            "category": intel["category"],
            "niche_query": intel["niche_query"],
            "description_excerpt": intel["description_excerpt"],
            "channel_tags": channel_tags,
            "trending_topics": [t.lstrip("#") for t in intel["trending_tags"]],
            "trending_videos": rotated_community[:6],
            "next_video_ideas": ideas,
            "suggestion_text": suggestion_text,
        })

    result = {"suggestions": suggestions}
    if not refresh and seed == 0:
        _cache["suggestions_default"] = (result, 200)
    return jsonify(result)


@app.route("/api/channel/<int:account_index>/ideas")
def api_channel_ideas(account_index: int):
    """Return top 10 next-video ideas for *account_index*. Supports
    ``?refresh=1&seed=<int>`` to generate fresh rotations."""
    if account_index < 0 or account_index >= MAX_ACCOUNTS:
        return jsonify({"error": "Invalid account index."}), 400
    try:
        yt = get_youtube_service(account_index)
    except PermissionError as exc:
        return _api_error_response(exc, account_index)

    info = _channel_info(yt, account_index)
    if info is None:
        return jsonify({"has_channel": False, "ideas": []})

    seed = request.args.get("seed", default=0, type=int)
    intel = _get_channel_niche_intel(yt, info, account_index)
    ideas = _build_next_video_ideas(
        combined_tags=intel["channel_tags"] or [intel["category"]],
        niche_label=intel["category"],
        community_videos=intel["community_videos"],
        seed=seed,
        limit=10,
    )
    return jsonify({
        "has_channel": True,
        "channel_index": account_index,
        "channel_name": intel["channel_name"],
        "ideas": ideas,
    })


@app.route("/api/content-calendar")
def api_content_calendar():
    """Generate a 7-day content calendar across authenticated channels based on
    each channel's description, tags, and trending community videos.
    Supports ``?refresh=1&seed=<int>``."""
    import random

    refresh = request.args.get("refresh", "0") == "1"
    seed = request.args.get("seed", default=0, type=int)
    if not refresh and seed == 0 and "calendar_default" in _cache:
        payload, code = _cache["calendar_default"]
        return jsonify(payload), code

    days_of_week = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    intels: list[dict] = []

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
        except PermissionError:
            continue
        info = _channel_info(yt, i)
        if info is None:
            continue
        intels.append(_get_channel_niche_intel(yt, info, i))

    if not intels:
        return jsonify({"calendar": []})

    rng = random.Random(seed) if seed else None
    per_ch_pools: dict[int, list[dict]] = {}
    for intel in intels:
        pool = list(intel["community_videos"])
        if rng and pool:
            rng.shuffle(pool)
        per_ch_pools[intel["channel_index"]] = pool

    calendar = []
    for day_idx, day_name in enumerate(days_of_week):
        intel = intels[day_idx % len(intels)]
        ch_idx = intel["channel_index"]
        community_videos = per_ch_pools.get(ch_idx, [])
        tags = [t.lstrip("#") for t in (intel["channel_tags"] or [intel["category"]])]

        is_short = ((day_idx + seed) % 2 == 1) or (day_idx == 6)
        fmt = "Short" if is_short else "Video"

        if community_videos:
            ref = community_videos[day_idx % len(community_videos)]
            ref_title = ref["title"]
            ref_views = ref["views"]
            ref_channel = ref["channelTitle"]
            ref_video_id = ref.get("videoId", "")
            ref_thumb = ref.get("thumbnail", "")
            short_ref = (ref_title[:48] + "…") if len(ref_title) > 48 else ref_title
            focus_tag = tags[(day_idx + seed) % len(tags)]
            if is_short:
                title = f"{focus_tag} Quick Take: {short_ref}"
                hook = f"Hook viewers in the first 3s around '{focus_tag}' inspired by {ref_channel}'s trending hit."
            else:
                title = f"{focus_tag} Deep Dive: {short_ref}"
                hook = f"Full-length story/guide expanding on '{ref_title}' ({ref_views:,} community views)."
            ref_tags = [t.lstrip("#") for t in ref.get("tags", [])]
            recommended_tags = list(dict.fromkeys(tags[:3] + ref_tags[:3]))[:5]
            based_on = f"Channel tags ({', '.join(tags[:2])}) + trending: \"{short_ref}\""
        else:
            ref_video_id = ""
            ref_title = ""
            ref_thumb = ""
            ref_channel = ""
            ref_views = 0
            focus_tag = tags[(day_idx + seed) % len(tags)]
            title = f"{focus_tag} — {'60s Highlight' if is_short else 'Featured Episode'}"
            hook = "Core niche upload built from your channel description & tags."
            recommended_tags = tags[:5]
            based_on = f"Channel description & tags ({', '.join(tags[:3])})"

        calendar.append({
            "day": day_name,
            "channel_index": ch_idx,
            "channel_name": intel["channel_name"],
            "format": fmt,
            "title": title,
            "hook": hook,
            "recommended_tags": recommended_tags,
            "based_on": based_on,
            "ref_video_id": ref_video_id,
            "ref_video_title": ref_title,
            "ref_thumbnail": ref_thumb,
            "ref_channel": ref_channel,
            "ref_views": ref_views,
        })

    result = {"calendar": calendar}
    if not refresh and seed == 0:
        _cache["calendar_default"] = (result, 200)
    return jsonify(result)


@app.route("/api/competitors")
def api_competitors():
    """Competitor analysis comparing each authenticated channel against top
    similar channels discovered via its niche description & tags.

    Supports ``?days=<int>&tag_page=<int>&refresh=1`` so switching the dashboard
    date range (7d / 28d / 90d) updates niche competitor discovery, period own
    stats, Growth Playbook, and priority tag batches.
    """
    refresh = request.args.get("refresh", "0") == "1"
    tag_page = max(0, request.args.get("tag_page", default=0, type=int))
    days = max(7, min(365, request.args.get("days", default=CONFIG.get("analytics_days", 28), type=int)))
    comp_cache_key = ("competitors", days, tag_page)
    if not refresh and comp_cache_key in _cache:
        payload, code = _cache[comp_cache_key]
        return jsonify(payload), code

    groups = []
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
        except PermissionError:
            continue
        info = _channel_info(yt, i)
        if info is None:
            continue

        intel = _get_channel_niche_intel(yt, info, i, days=days)
        own_vids = intel["channel_video_count"]
        own_views = intel["channel_views"]

        # Fetch own period views from Analytics for the requested days window
        period_views = None
        try:
            yta = get_analytics_service(i)
            a_resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_date.isoformat(),
                endDate=end_date.isoformat(),
                metrics="views",
            ).execute()
            a_rows = a_resp.get("rows", [])
            if a_rows:
                period_views = int(a_rows[0][0])
        except Exception:
            period_views = None

        display_views = period_views if period_views is not None else own_views
        own_avg = int(display_views / own_vids) if own_vids > 0 else 0

        competitors = intel["competitors"]
        comp_avg_views = (
            int(sum(c["avg_views_per_video"] for c in competitors) / len(competitors))
            if competitors
            else 0
        )

        # Rank all competitor tags across niche community videos by priority (views * frequency)
        own_tag_set = {x.lower().lstrip("#") for x in intel["channel_tags"]}
        tag_scores: dict[str, int] = {}
        tag_display: dict[str, str] = {}
        for cv in intel.get("community_videos", []):
            v_weight = max(1, int(cv.get("views", 0) // 1000))
            for raw_t in cv.get("tags", []):
                clean_t = raw_t.strip().lstrip("#")
                key_t = clean_t.lower()
                if len(clean_t) < 2 or key_t in own_tag_set:
                    continue
                tag_display.setdefault(key_t, clean_t)
                tag_scores[key_t] = tag_scores.get(key_t, 0) + v_weight + 100

        ranked_tags = [
            tag_display[k]
            for k, _ in sorted(tag_scores.items(), key=lambda kv: kv[1], reverse=True)
        ][:30]

        page_size = 6
        if ranked_tags:
            total_pages = max(1, (len(ranked_tags) + page_size - 1) // page_size)
            cur_page = tag_page % total_pages
            start_idx = cur_page * page_size
            batch_tags = ranked_tags[start_idx: start_idx + page_size]
            if len(batch_tags) < page_size and len(ranked_tags) >= page_size:
                batch_tags = ranked_tags[-page_size:]
        else:
            total_pages = 1
            cur_page = 0
            batch_tags = []

        groups.append({
            "channel_index": i,
            "channel_name": intel["channel_name"],
            "channel_thumbnail": intel["channel_thumbnail"],
            "category": intel["category"],
            "niche_query": intel["niche_query"],
            "days": days,
            "own_stats": {
                "subscribers": intel["channel_subscribers"],
                "views": display_views,
                "lifetime_views": own_views,
                "video_count": own_vids,
                "avg_views_per_video": own_avg,
                "period_views": period_views,
            },
            "benchmark_avg_views": comp_avg_views,
            "suggested_competitor_tags": batch_tags,
            "all_competitor_tags": ranked_tags,
            "tag_page": cur_page,
            "tag_total_pages": total_pages,
            "competitor_differences": intel.get("competitor_differences", []),
            "competitors": competitors,
        })

    result = {"competitor_groups": groups, "days": days}
    if not refresh:
        _cache[comp_cache_key] = (result, 200)
    return jsonify(result)


# City / town -> District mapping (focused on Karnataka & major Indian hubs)
_CITY_TO_DISTRICT: dict[str, str] = {
    # Karnataka — Bengaluru Urban & Rural
    "bengaluru": "Bengaluru (Karnataka)",
    "bangalore": "Bengaluru (Karnataka)",
    "madanayakanahalli": "Bengaluru (Karnataka)",
    "yelahanka": "Bengaluru (Karnataka)",
    "whitefield": "Bengaluru (Karnataka)",
    "kengeri": "Bengaluru (Karnataka)",
    "electronic city": "Bengaluru (Karnataka)",
    "dasarahalli": "Bengaluru (Karnataka)",
    "bommanahalli": "Bengaluru (Karnataka)",
    "mahadevapura": "Bengaluru (Karnataka)",
    "hoskote": "Bengaluru Rural (Karnataka)",
    "nelamangala": "Bengaluru Rural (Karnataka)",
    "devanahalli": "Bengaluru Rural (Karnataka)",
    "doddaballapura": "Bengaluru Rural (Karnataka)",
    "anekal": "Bengaluru (Karnataka)",
    # Karnataka — Davanagere, Hubballi-Dharwad, Mysuru, etc.
    "davanagere": "Davanagere (Karnataka)",
    "harihar": "Davanagere (Karnataka)",
    "hubballi": "Dharwad / Hubballi (Karnataka)",
    "hubli": "Dharwad / Hubballi (Karnataka)",
    "dharwad": "Dharwad / Hubballi (Karnataka)",
    "mysuru": "Mysuru (Karnataka)",
    "mysore": "Mysuru (Karnataka)",
    "nanjangud": "Mysuru (Karnataka)",
    "mangaluru": "Dakshina Kannada (Karnataka)",
    "mangalore": "Dakshina Kannada (Karnataka)",
    "puttur": "Dakshina Kannada (Karnataka)",
    "bantwal": "Dakshina Kannada (Karnataka)",
    "belagavi": "Belagavi (Karnataka)",
    "belgaum": "Belagavi (Karnataka)",
    "gokak": "Belagavi (Karnataka)",
    "tumakuru": "Tumakuru (Karnataka)",
    "tumkur": "Tumakuru (Karnataka)",
    "tiptur": "Tumakuru (Karnataka)",
    "sira": "Tumakuru (Karnataka)",
    "shivamogga": "Shivamogga (Karnataka)",
    "shimoga": "Shivamogga (Karnataka)",
    "bhadravati": "Shivamogga (Karnataka)",
    "sagar": "Shivamogga (Karnataka)",
    "ballari": "Ballari (Karnataka)",
    "bellary": "Ballari (Karnataka)",
    "hosapete": "Vijayanagara (Karnataka)",
    "hospet": "Vijayanagara (Karnataka)",
    "kalaburagi": "Kalaburagi (Karnataka)",
    "gulbarga": "Kalaburagi (Karnataka)",
    "udupi": "Udupi (Karnataka)",
    "manipal": "Udupi (Karnataka)",
    "kundapura": "Udupi (Karnataka)",
    "karkala": "Udupi (Karnataka)",
    "vijayapura": "Vijayapura (Karnataka)",
    "bijapur": "Vijayapura (Karnataka)",
    "hassan": "Hassan (Karnataka)",
    "arsikere": "Hassan (Karnataka)",
    "mandya": "Mandya (Karnataka)",
    "maddur": "Mandya (Karnataka)",
    "chitradurga": "Chitradurga (Karnataka)",
    "challakere": "Chitradurga (Karnataka)",
    "kolar": "Kolar (Karnataka)",
    "kgf": "Kolar (Karnataka)",
    "robertsonpet": "Kolar (Karnataka)",
    "chikkamagaluru": "Chikkamagaluru (Karnataka)",
    "chikmagalur": "Chikkamagaluru (Karnataka)",
    "bidar": "Bidar (Karnataka)",
    "raichur": "Raichur (Karnataka)",
    "sindhanur": "Raichur (Karnataka)",
    "gadag": "Gadag (Karnataka)",
    "haveri": "Haveri (Karnataka)",
    "ranebennur": "Haveri (Karnataka)",
    "koppal": "Koppal (Karnataka)",
    "gangavati": "Koppal (Karnataka)",
    "bagalkot": "Bagalkot (Karnataka)",
    "bagalkote": "Bagalkot (Karnataka)",
    "yadgir": "Yadgir (Karnataka)",
    "chamarajanagar": "Chamarajanagar (Karnataka)",
    "kodagu": "Kodagu (Karnataka)",
    "madikeri": "Kodagu (Karnataka)",
    "ramanagara": "Ramanagara (Karnataka)",
    "channapatna": "Ramanagara (Karnataka)",
    "kanakapura": "Ramanagara (Karnataka)",
    "chikkaballapura": "Chikkaballapura (Karnataka)",
    "chintamani": "Chikkaballapura (Karnataka)",
    "karwar": "Uttara Kannada (Karnataka)",
    "sirsi": "Uttara Kannada (Karnataka)",
    "bhatkal": "Uttara Kannada (Karnataka)",
    # Other major Indian hubs
    "mumbai": "Mumbai (Maharashtra)",
    "navi mumbai": "Thane / Navi Mumbai (Maharashtra)",
    "thane": "Thane (Maharashtra)",
    "pune": "Pune (Maharashtra)",
    "pimpri-chinchwad": "Pune (Maharashtra)",
    "nagpur": "Nagpur (Maharashtra)",
    "nashik": "Nashik (Maharashtra)",
    "hyderabad": "Hyderabad (Telangana)",
    "secunderabad": "Hyderabad (Telangana)",
    "chennai": "Chennai (Tamil Nadu)",
    "coimbatore": "Coimbatore (Tamil Nadu)",
    "madurai": "Madurai (Tamil Nadu)",
    "new delhi": "Delhi NCR",
    "delhi": "Delhi NCR",
    "gurugram": "Gurugram (Delhi NCR)",
    "noida": "Gautam Buddha Nagar (Delhi NCR)",
    "kolkata": "Kolkata (West Bengal)",
    "ahmedabad": "Ahmedabad (Gujarat)",
    "surat": "Surat (Gujarat)",
    "jaipur": "Jaipur (Rajasthan)",
    "kochi": "Ernakulam / Kochi (Kerala)",
    "thiruvananthapuram": "Thiruvananthapuram (Kerala)",
    "visakhapatnam": "Visakhapatnam (Andhra Pradesh)",
    "vijayawada": "NTR / Vijayawada (Andhra Pradesh)",
    "tirupati": "Tirupati (Andhra Pradesh)",
}


def _map_city_to_district(city: str, country: str) -> str:
    """Resolve a city/town name to its district where known, or fall back to
    ``City (Country)``."""
    clean = (city or "").strip()
    if not clean:
        return f"Unknown ({country or 'ZZ'})"
    matched = _CITY_TO_DISTRICT.get(clean.lower())
    if matched:
        return matched
    return f"{clean} ({country})" if country else clean


@app.route("/api/locations")
@cached("locations")
def api_locations():
    """Top 10 audience locations (grouped by District, City, and Country) across
    all authenticated channels using YouTube Analytics API v2."""
    days = max(7, min(365, request.args.get("days", default=CONFIG.get("analytics_days", 28), type=int)))
    end_date = datetime.now(timezone.utc).date()
    start_date = end_date - timedelta(days=days)
    start_str = start_date.isoformat()
    end_str = end_date.isoformat()

    city_agg: dict[tuple[str, str], dict] = {}
    district_agg: dict[tuple[str, str], dict] = {}
    country_agg: dict[str, dict] = {}
    ch_buckets: dict[int, dict] = {}
    channel_names: dict[int, str] = {}
    total_city_views = 0
    total_country_views = 0

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
            yta = get_analytics_service(i)
        except PermissionError:
            continue

        info = _channel_info(yt, i)
        if info is None:
            continue
        ch_name = info.get("snippet", {}).get("title", f"Channel {i + 1}")
        channel_names[i] = ch_name
        ch_buckets[i] = {
            "city": {},
            "district": {},
            "country": {},
            "total_city_views": 0,
            "total_country_views": 0,
        }

        # City-level query
        try:
            resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_str,
                endDate=end_str,
                dimensions="country,city",
                metrics="views,estimatedMinutesWatched",
                sort="-views",
                maxResults=25,
            ).execute()
            headers = [h["name"] for h in resp.get("columnHeaders", [])]
            for row in resp.get("rows", []):
                rd = dict(zip(headers, row))
                country = rd.get("country", "")
                city = rd.get("city", "")
                views = int(rd.get("views", 0))
                watch = int(rd.get("estimatedMinutesWatched", 0))
                if not city or views <= 0:
                    continue

                total_city_views += views
                ch_buckets[i]["total_city_views"] += views
                district = _map_city_to_district(city, country)

                c_key = (city, country)
                for target_c in (city_agg, ch_buckets[i]["city"]):
                    if c_key not in target_c:
                        target_c[c_key] = {
                            "name": city,
                            "district": district,
                            "country": country,
                            "views": 0,
                            "watch_time": 0,
                            "channels": {},
                        }
                    target_c[c_key]["views"] += views
                    target_c[c_key]["watch_time"] += watch
                    target_c[c_key]["channels"][i] = target_c[c_key]["channels"].get(i, 0) + views

                d_key = (district, country)
                for target_d in (district_agg, ch_buckets[i]["district"]):
                    if d_key not in target_d:
                        target_d[d_key] = {
                            "name": district,
                            "country": country,
                            "cities": [],
                            "views": 0,
                            "watch_time": 0,
                            "channels": {},
                        }
                    if city not in target_d[d_key]["cities"]:
                        target_d[d_key]["cities"].append(city)
                    target_d[d_key]["views"] += views
                    target_d[d_key]["watch_time"] += watch
                    target_d[d_key]["channels"][i] = target_d[d_key]["channels"].get(i, 0) + views
        except HttpError as exc:
            logger.warning("City analytics query failed for account %d: %s", i, exc)

        # Country-level query (includes views below city privacy thresholds)
        try:
            c_resp = yta.reports().query(
                ids="channel==MINE",
                startDate=start_str,
                endDate=end_str,
                dimensions="country",
                metrics="views,estimatedMinutesWatched",
                sort="-views",
                maxResults=15,
            ).execute()
            c_headers = [h["name"] for h in c_resp.get("columnHeaders", [])]
            for row in c_resp.get("rows", []):
                rd = dict(zip(c_headers, row))
                country = rd.get("country", "")
                views = int(rd.get("views", 0))
                watch = int(rd.get("estimatedMinutesWatched", 0))
                if not country or views <= 0:
                    continue
                total_country_views += views
                ch_buckets[i]["total_country_views"] += views
                for target_co in (country_agg, ch_buckets[i]["country"]):
                    if country not in target_co:
                        target_co[country] = {
                            "name": country,
                            "country": country,
                            "views": 0,
                            "watch_time": 0,
                            "channels": {},
                        }
                    target_co[country]["views"] += views
                    target_co[country]["watch_time"] += watch
                    target_co[country]["channels"][i] = target_co[country]["channels"].get(i, 0) + views
        except HttpError as exc:
            logger.warning("Country analytics query failed for account %d: %s", i, exc)

    def _finalize(items: list[dict], denom: int) -> list[dict]:
        items.sort(key=lambda x: x["views"], reverse=True)
        top = items[:10]
        result = []
        for it in top:
            copy_it = dict(it)
            copy_it["share_pct"] = round(100.0 * copy_it["views"] / denom, 1) if denom > 0 else 0.0
            copy_it["channel_breakdown"] = [
                {"index": idx, "name": channel_names.get(idx, f"Channel {idx + 1}"), "views": v}
                for idx, v in sorted(copy_it["channels"].items(), key=lambda kv: kv[1], reverse=True)
            ]
            del copy_it["channels"]
            result.append(copy_it)
        return result

    top_districts = _finalize(list(district_agg.values()), total_city_views or total_country_views)
    top_cities = _finalize(list(city_agg.values()), total_city_views or total_country_views)
    top_countries = _finalize(list(country_agg.values()), total_country_views)

    by_channel = {}
    for idx, b in ch_buckets.items():
        c_denom = b["total_city_views"] or b["total_country_views"]
        by_channel[str(idx)] = {
            "channel_name": channel_names.get(idx, f"Channel {idx + 1}"),
            "top_districts": _finalize(list(b["district"].values()), c_denom),
            "top_cities": _finalize(list(b["city"].values()), c_denom),
            "top_countries": _finalize(list(b["country"].values()), b["total_country_views"]),
            "total_city_views": b["total_city_views"],
            "total_country_views": b["total_country_views"],
        }

    return jsonify({
        "top_districts": top_districts,
        "top_cities": top_cities,
        "top_countries": top_countries,
        "by_channel": by_channel,
        "total_city_views": total_city_views,
        "total_country_views": total_country_views,
        "note": (
            "YouTube Analytics provides city-level audience data (grouped into districts where matched); "
            "smaller cities/towns below YouTube's privacy threshold are included in Country totals."
        ),
    })


VALID_THEME_COLORS = {
    "crimson", "cobalt", "violet", "emerald", "amber",
    "cyan", "rose", "tangerine", "indigo", "teal", "fuchsia",
}


VALID_COLOR_MODES = {"dark", "light"}


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    """Get or update user settings (``creator_name``, ``theme_color``, ``color_mode``) in *config.json*."""
    if request.method == "GET":
        return jsonify({
            "creator_name": CONFIG.get("creator_name", "Creator"),
            "theme_color": CONFIG.get("theme_color", "crimson"),
            "color_mode": CONFIG.get("color_mode", "dark"),
            "max_accounts": MAX_ACCOUNTS,
        })

    payload = request.get_json(silent=True) or {}
    if "creator_name" in payload:
        creator_name = (payload.get("creator_name") or "").strip() or "Creator"
        CONFIG["creator_name"] = creator_name[:60]

    if "theme_color" in payload:
        req_theme = str(payload.get("theme_color") or "").strip().lower()
        CONFIG["theme_color"] = req_theme if req_theme in VALID_THEME_COLORS else "crimson"

    if "color_mode" in payload:
        req_mode = str(payload.get("color_mode") or "").strip().lower()
        CONFIG["color_mode"] = req_mode if req_mode in VALID_COLOR_MODES else "dark"

    try:
        disk_cfg = {}
        if CONFIG_PATH.exists():
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                disk_cfg = json.load(fh)
        disk_cfg["creator_name"] = CONFIG.get("creator_name", "Creator")
        disk_cfg["theme_color"] = CONFIG.get("theme_color", "crimson")
        disk_cfg["color_mode"] = CONFIG.get("color_mode", "dark")
        with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
            json.dump(disk_cfg, fh, indent=2)
    except OSError as exc:
        logger.error("Failed to save settings to config.json: %s", exc)
        return jsonify({"error": "Failed to save settings."}), 500

    return jsonify({
        "success": True,
        "creator_name": CONFIG.get("creator_name", "Creator"),
        "theme_color": CONFIG.get("theme_color", "crimson"),
        "color_mode": CONFIG.get("color_mode", "dark"),
    })


@app.route("/api/comments")
@cached("comments")
def api_comments():
    """Fetch recent comments / viewer feedback across all authenticated
    channels (and grouped by channel index)."""
    all_comments: list[dict] = []
    by_channel: dict[str, dict] = {}

    for i in range(MAX_ACCOUNTS):
        try:
            yt = get_youtube_service(i)
        except PermissionError:
            continue

        info = _channel_info(yt, i)
        if info is None:
            continue

        channel_id = info.get("id", "")
        channel_name = info.get("snippet", {}).get("title", f"Channel {i + 1}")
        ch_comments: list[dict] = []
        note = None

        try:
            resp = yt.commentThreads().list(
                part="snippet,replies",
                allThreadsRelatedToChannelId=channel_id,
                maxResults=15,
                order="time",
                textFormat="plainText",
            ).execute()

            items = resp.get("items", [])
            vid_ids = list({
                it["snippet"]["topLevelComment"]["snippet"].get("videoId")
                for it in items
                if it.get("snippet", {}).get("topLevelComment", {}).get("snippet", {}).get("videoId")
            })
            vid_titles: dict[str, str] = {}
            if vid_ids:
                try:
                    v_resp = yt.videos().list(part="snippet", id=",".join(vid_ids[:25])).execute()
                    for v in v_resp.get("items", []):
                        vid_titles[v["id"]] = v["snippet"]["title"]
                except HttpError:
                    pass

            for it in items:
                top_snip = it.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                vid_id = top_snip.get("videoId") or it.get("snippet", {}).get("videoId") or ""
                entry = {
                    "id": it.get("id"),
                    "channel_index": i,
                    "channel_name": channel_name,
                    "author": top_snip.get("authorDisplayName", "Viewer"),
                    "author_avatar": top_snip.get("authorProfileImageUrl"),
                    "text": top_snip.get("textDisplay", ""),
                    "likes": int(top_snip.get("likeCount", 0)),
                    "replies": int(it.get("snippet", {}).get("totalReplyCount", 0)),
                    "publishedAt": top_snip.get("publishedAt"),
                    "videoId": vid_id,
                    "videoTitle": vid_titles.get(vid_id, "Channel Video" if vid_id else "Channel Discussion"),
                }
                ch_comments.append(entry)
                all_comments.append(entry)
            if not ch_comments:
                note = "No comments posted yet on this channel (comments are also hidden on Made-for-Kids videos)."
        except HttpError as exc:
            reason, msg = _parse_google_error(exc)
            if exc.resp.status == 403 and reason == "insufficientPermissions":
                note = (
                    "Comments require the 'youtube.force-ssl' permission. "
                    "Add it in Google Cloud Console → Data Access, then reconnect this channel in Settings."
                )
            elif exc.resp.status == 403 and reason in ("commentsDisabled", "forbidden"):
                note = "Comments are disabled on this channel or its videos (common on Made-for-Kids channels)."
            else:
                logger.warning("Comments fetch failed for account %d: %s", i, msg)
                note = "Unable to load comments for this channel right now."

        by_channel[str(i)] = {
            "channel_name": channel_name,
            "comments": ch_comments,
            "note": note,
        }

    all_comments.sort(key=lambda c: c.get("publishedAt") or "", reverse=True)

    return jsonify({
        "comments": all_comments[:20],
        "by_channel": by_channel,
    })


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_error):
    """Handle 404 errors with a JSON response."""
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(_error):
    """Handle uncaught 500 errors with a JSON response."""
    return jsonify({"error": "Internal server error"}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    server_cfg = CONFIG.get("server", {})
    host = server_cfg.get("host", "127.0.0.1")
    port = server_cfg.get("port", CONFIG.get("port", 5050))
    debug = server_cfg.get("debug", CONFIG.get("debug", True))
    logger.info("Starting YouTube Command Center on http://%s:%d (debug=%s)", host, port, debug)
    app.run(host=host, port=port, debug=debug)
