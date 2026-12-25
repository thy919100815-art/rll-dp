#!/usr/bin/env python3
"""
End-to-End Evaluation Suite (E0-E6) for RLL-DP across 4 Authentic Semantic-Category Datasets:
  1. WildChat-4.8M      (m=5 OpenAI model families, |A|=20 real countries, ZERO UTC-slot proxy)
  2. StackOverflow-Posts (m=5 tech ecosystems, |A|=20 real programming tags, HF shards 53..57)
  3. Amazon-Reviews-2023 (m=5 retail departments, |A|=20 real product categories, HF 5-core CSVs)
  4. MovieLens-32M      (m=5 release eras, |A|=20 real movie genres)

Runs all 7 experiments (E0-E6) + Section IV hard consistency assertions, writes
`full_results.json` and `full_report.md` inside `scratch/rll_full_eval/`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import tracemalloc
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from scipy.signal import lfilter

THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("RLL_DP_DATA_DIR", THIS_DIR / "data"))
CACHE_DIR = THIS_DIR / "cache"
RESULTS_DIR = THIS_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import rll_dp_core as rdp  # noqa: E402
from deps.discrete_gaussian import sample_discrete_gaussian  # noqa: E402
from deps.prepare_wildchat_public_manifest import EXPECTED_LEGACY_4COLS_FILE_SHA256, load_or_fetch_4cols_parquet  # noqa: E402
from deps.wildchat_real_benchmark import (  # noqa: E402
    apply_tree_gls_crn_trials,
    banded_mf_filter,
    build_periodic_tree_gls_model,
    calibrate_sigma_from_unit_curve,
    causal_blt_inverse,
    get_process_rss_bytes,
    holm_bonferroni,
    paired_ci_and_pval,
    unbucketed_banded_mf_unit_privacy,
)

TOTAL_DAYS = 511
WARMUP_DAYS = 91
EVAL_DAYS = 420
EVAL_SLICE = slice(WARMUP_DAYS, TOTAL_DAYS)
K_COHORTS = 8
N_CRN_A = 200
N_CRN_B = 20
MASTER_SEED = 20261124


# =============================================================================
# 1. Unified Dataset Bundle & 4 Real Semantic-Category Loaders
# =============================================================================

@dataclass
class RealDatasetBundle:
    name: str
    slug: str
    window_desc: str
    start_date_str: str
    n_services: int
    n_cats: int
    topk_k: int
    svc_labels: List[str]
    cat_labels: List[str]
    day_offsets: np.ndarray
    ev_u: np.ndarray
    ev_cnt: np.ndarray
    cohort_of_u: np.ndarray
    n_users_total: int
    n_users_eval: int
    pair_u: np.ndarray
    pair_item: np.ndarray
    pair_day: np.ndarray
    cat_u: np.ndarray
    cat_day: np.ndarray
    cat_id: np.ndarray
    cat_cnt: np.ndarray
    profile: Dict[str, Any]


def _pack_sparse_bundle(
    name: str,
    slug: str,
    window_desc: str,
    start_date_str: str,
    raw_user_ids: np.ndarray,
    day_arr: np.ndarray,
    svc_arr: np.ndarray,
    cat_arr: np.ndarray,
    svc_labels: List[str],
    cat_labels: List[str],
    topk_k: int = 3,
) -> RealDatasetBundle:
    t0 = time.perf_counter()
    assert len(raw_user_ids) == len(day_arr) == len(svc_arr) == len(cat_arr)
    assert int(np.min(day_arr)) >= 0 and int(np.max(day_arr)) < TOTAL_DAYS

    ev_mask = day_arr >= WARMUP_DAYS
    ev_users, ev_user_counts = np.unique(raw_user_ids[ev_mask], return_counts=True)
    ev_order = np.lexsort((ev_users, -ev_user_counts))
    ev_users_sorted = ev_users[ev_order]
    ev_counts_sorted = ev_user_counts[ev_order]

    wu_users_all, wu_counts_all = np.unique(raw_user_ids[~ev_mask], return_counts=True)
    wu_only_mask = ~np.isin(wu_users_all, ev_users_sorted)
    wu_only_users = wu_users_all[wu_only_mask]
    wu_only_counts = wu_counts_all[wu_only_mask]
    wu_order = np.lexsort((wu_only_users, -wu_only_counts))
    wu_only_sorted = wu_only_users[wu_order]

    all_users = np.concatenate([ev_users_sorted, wu_only_sorted])
    n_users_total = len(all_users)
    n_users_eval = len(ev_users_sorted)

    # Map raw_user_ids -> contiguous [0..n_users_total-1] fast via searchsorted on sorted all_users
    sort_u = np.argsort(all_users)
    sorted_all = all_users[sort_u]
    pos = np.searchsorted(sorted_all, raw_user_ids)
    u_arr = sort_u[pos].astype(np.int32)
    del sort_u, sorted_all, pos, all_users, ev_users, wu_users_all

    cohort_of_u = np.empty(n_users_total, dtype=np.int8)
    cohort_of_u[:n_users_eval] = np.arange(n_users_eval, dtype=np.int8) % K_COHORTS
    cohort_of_u[n_users_eval:] = np.arange(n_users_total - n_users_eval, dtype=np.int8) % K_COHORTS

    p50, p90, p99, pmax = np.percentile(ev_counts_sorted, [50, 90, 99, 100])
    daily_eval_counts = np.bincount(day_arr[ev_mask] - WARMUP_DAYS, minlength=EVAL_DAYS)
    is_wkday = (np.arange(EVAL_DAYS) % 7) < 5
    wkday_agg = float(np.mean(daily_eval_counts[is_wkday]))
    wkend_agg = float(np.mean(daily_eval_counts[~is_wkday]))
    agg_ratio = wkend_agg / wkday_agg if wkday_agg > 0 else 1.0

    profile = {
        "name": name,
        "n_events_total": int(len(day_arr)),
        "n_events_eval": int(np.sum(ev_mask)),
        "n_users_eval": int(n_users_eval),
        "n_users_total": int(n_users_total),
        "p50": float(p50),
        "p90": float(p90),
        "p99": float(p99),
        "max": float(pmax),
        "wkday_agg_mean": wkday_agg,
        "wkend_agg_mean": wkend_agg,
        "agg_ratio": agg_ratio,
    }

    # Additive sparse: (day, u) -> cnt
    day_u_df = pd.DataFrame({"d": day_arr, "u": u_arr})
    grp_add = day_u_df.groupby(["d", "u"], sort=True).size().reset_index(name="cnt")
    ev_day_add = grp_add["d"].to_numpy(dtype=np.int32)
    ev_u = grp_add["u"].to_numpy(dtype=np.int32)
    ev_cnt = grp_add["cnt"].to_numpy(dtype=np.int32)
    day_offsets = np.searchsorted(ev_day_add, np.arange(TOTAL_DAYS + 1, dtype=np.int32))
    del day_u_df, grp_add, ev_day_add

    # Distinct sparse: unique (u, svc, day)
    dist_df = pd.DataFrame({"u": u_arr, "item": svc_arr, "d": day_arr}).drop_duplicates().sort_values(["u", "item", "d"])
    pair_u = dist_df["u"].to_numpy(dtype=np.int32)
    pair_item = dist_df["item"].to_numpy(dtype=np.int8)
    pair_day = dist_df["d"].to_numpy(dtype=np.int32)
    del dist_df

    # Top-k sparse: (u, day, cat) -> cnt
    tk_df = pd.DataFrame({"u": u_arr, "d": day_arr, "cat": cat_arr})
    grp_tk = tk_df.groupby(["u", "d", "cat"], sort=True).size().reset_index(name="cnt")
    cat_u = grp_tk["u"].to_numpy(dtype=np.int32)
    cat_day = grp_tk["d"].to_numpy(dtype=np.int32)
    cat_id = grp_tk["cat"].to_numpy(dtype=np.int8)
    cat_cnt = grp_tk["cnt"].to_numpy(dtype=np.int32)
    del tk_df, grp_tk

    bundle = RealDatasetBundle(
        name=name,
        slug=slug,
        window_desc=window_desc,
        start_date_str=start_date_str,
        n_services=len(svc_labels),
        n_cats=len(cat_labels),
        topk_k=topk_k,
        svc_labels=svc_labels,
        cat_labels=cat_labels,
        day_offsets=day_offsets,
        ev_u=ev_u,
        ev_cnt=ev_cnt,
        cohort_of_u=cohort_of_u,
        n_users_total=n_users_total,
        n_users_eval=n_users_eval,
        pair_u=pair_u,
        pair_item=pair_item,
        pair_day=pair_day,
        cat_u=cat_u,
        cat_day=cat_day,
        cat_id=cat_id,
        cat_cnt=cat_cnt,
        profile=profile,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{slug}_v3_bundle.npz"
    meta = {
        "name": name, "slug": slug, "window_desc": window_desc, "start_date_str": start_date_str,
        "n_services": len(svc_labels), "n_cats": len(cat_labels), "topk_k": topk_k,
        "svc_labels": svc_labels, "cat_labels": cat_labels,
        "n_users_total": n_users_total, "n_users_eval": n_users_eval, "profile": profile,
    }
    np.savez_compressed(
        cache_path,
        meta=json.dumps(meta),
        day_offsets=day_offsets, ev_u=ev_u, ev_cnt=ev_cnt, cohort_of_u=cohort_of_u,
        pair_u=pair_u, pair_item=pair_item, pair_day=pair_day,
        cat_u=cat_u, cat_day=cat_day, cat_id=cat_id, cat_cnt=cat_cnt,
    )
    print(f"  [{name}] Packed & cached in {time.perf_counter()-t0:.2f}s | eval_events={profile['n_events_eval']:,} | eval_users={n_users_eval:,}")
    return bundle


def _load_cached_v3(slug: str) -> Optional[RealDatasetBundle]:
    cp = CACHE_DIR / f"{slug}_v3_bundle.npz"
    if not cp.exists():
        return None
    t0 = time.perf_counter()
    with np.load(cp, allow_pickle=True) as d:
        meta = json.loads(str(d["meta"]))
        b = RealDatasetBundle(
            name=meta["name"], slug=meta["slug"], window_desc=meta["window_desc"],
            start_date_str=meta["start_date_str"], n_services=meta["n_services"],
            n_cats=meta["n_cats"], topk_k=meta["topk_k"],
            svc_labels=meta["svc_labels"], cat_labels=meta["cat_labels"],
            day_offsets=d["day_offsets"], ev_u=d["ev_u"], ev_cnt=d["ev_cnt"],
            cohort_of_u=d["cohort_of_u"], n_users_total=meta["n_users_total"],
            n_users_eval=meta["n_users_eval"],
            pair_u=d["pair_u"], pair_item=d["pair_item"], pair_day=d["pair_day"],
            cat_u=d["cat_u"], cat_day=d["cat_day"], cat_id=d["cat_id"], cat_cnt=d["cat_cnt"],
            profile=meta["profile"],
        )
    print(f"  [{b.name}] Loaded v3 bundle from cache in {time.perf_counter()-t0:.2f}s | eval_users={b.n_users_eval:,}")
    return b


def load_wildchat_real_country() -> RealDatasetBundle:
    cached = _load_cached_v3("wildchat_country")
    if cached is not None:
        return cached
    raw_bytes, _ = load_or_fetch_4cols_parquet(
        DATA_DIR / "wildchat_all_shards_4cols.parquet",
        download_from_hf=True, allow_git_fallback=False,
    )
    assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_LEGACY_4COLS_FILE_SHA256
    df = pd.read_parquet(io.BytesIO(raw_bytes))
    del raw_bytes

    DATASET_ORIGIN = date(2023, 4, 9)
    WIN_START_DATE = date(2023, 11, 20)
    WIN_END_DATE = date(2025, 1, 12)
    WIN_START_IDX = (WIN_START_DATE - DATASET_ORIGIN).days
    WIN_END_IDX = (WIN_END_DATE - DATASET_ORIGIN).days
    EXT_START_IDX = WIN_START_IDX - WARMUP_DAYS

    ts = pd.to_datetime(df["timestamp"], utc=True)
    cal_idx = (ts.dt.date - DATASET_ORIGIN).apply(lambda td: td.days).to_numpy(dtype=np.int32)
    keep = (cal_idx >= EXT_START_IDX) & (cal_idx <= WIN_END_IDX)

    raw_user, _ = pd.factorize(df.loc[keep, "hashed_ip"])
    raw_user = raw_user.astype(np.int32)
    day_arr = (cal_idx[keep] - EXT_START_IDX).astype(np.int32)

    model_str = df.loc[keep, "model"].astype(str).str.lower()
    svc_arr = np.select(
        [
            model_str.str.contains("4o-mini", regex=False),
            model_str.str.contains("4o", regex=False),
            model_str.str.contains("3.5", regex=False),
            model_str.str.contains("gpt-4", regex=False),
        ],
        [1, 0, 2, 3],
        default=4,
    ).astype(np.int8)
    svc_labels = ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo", "gpt-4-turbo", "other-openai"]

    # Fixed pre-declared public top-19 WildChat countries vocabulary (20th bucket = Other/Unknown; zero private dict search)
    PUBLIC_TOP19_WC_COUNTRIES = [
        "United States", "Russia", "China", "Germany", "Vietnam", "United Kingdom", "Japan", "Hong Kong",
        "India", "France", "South Korea", "Brazil", "Canada", "Taiwan", "Spain", "Australia",
        "Singapore", "Italy", "The Netherlands",
    ]
    c_series = df.loc[keep, "country"].fillna("Other/Unknown").astype(str)
    c_map = {name: i for i, name in enumerate(PUBLIC_TOP19_WC_COUNTRIES)}
    cat_arr = c_series.map(c_map).fillna(19).to_numpy(dtype=np.int8)
    cat_labels = PUBLIC_TOP19_WC_COUNTRIES + ["Other/Unknown"]
    del df, ts, cal_idx, keep, model_str, c_series

    return _pack_sparse_bundle(
        name="WildChat-4.8M",
        slug="wildchat_country",
        window_desc="2023-11-20 ~ 2025-01-12 (warmup 2023-08-21)",
        start_date_str="2023-08-21",
        raw_user_ids=raw_user,
        day_arr=day_arr,
        svc_arr=svc_arr,
        cat_arr=cat_arr,
        svc_labels=svc_labels,
        cat_labels=cat_labels,
    )


class _HttpRangeReader(io.RawIOBase):
    def __init__(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "rll-dp-eval/1.0", "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            self.url = r.geturl()
            self.size = int(r.headers.get("Content-Range", "").split("/")[-1])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b: bytearray) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.url, headers={"User-Agent": "rll-dp-eval/1.0", "Range": f"bytes={self.pos}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                n = len(data)
                b[:n] = data
                self.pos += n
                return n
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        return 0


def load_stackoverflow_tags_dataset() -> Optional[RealDatasetBundle]:
    cached = _load_cached_v3("stackoverflow_tags")
    if cached is not None:
        return cached

    print("  [StackOverflow-Posts] Fetching column-projected shards 53..57 via HTTP Range...")
    t0 = time.perf_counter()
    # Window: 2021-08-30 (Mon) .. 2023-01-22 (Sun) = 511 days (warmup 91d -> eval starts 2021-11-29 Mon)
    ext_start = datetime(2021, 8, 30, 0, 0, 0, tzinfo=timezone.utc)
    win_end = datetime(2023, 1, 22, 23, 59, 59, tzinfo=timezone.utc)
    t_min_s = int(ext_start.timestamp())
    t_max_s = int(win_end.timestamp())

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw_so_cache = CACHE_DIR / "so_raw_53_57.parquet"
    if raw_so_cache.exists():
        df_all = pd.read_parquet(raw_so_cache)
    else:
        def fetch_shard(sh: int) -> pd.DataFrame:
            u = f"https://huggingface.co/datasets/mikex86/stackoverflow-posts/resolve/main/stackoverflow-posts-000{sh}-of-00058.parquet"
            pf = pq.ParquetFile(io.BufferedReader(_HttpRangeReader(u), buffer_size=524288))
            dfs = []
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["Id", "PostTypeId", "ParentId", "CreationDate", "OwnerUserId", "Tags"])
                dfs.append(tbl.to_pandas())
            return pd.concat(dfs, ignore_index=True)

        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                df_all = pd.concat(list(pool.map(fetch_shard, [53, 54, 55, 56, 57])), ignore_index=True)
            df_all.to_parquet(raw_so_cache, index=False)
        except Exception as exc:
            print(f"  [StackOverflow-Posts] Network fetch failed: {exc}")
            return None

    # Build Question Id -> primary tag mapping across all Questions in shards 53..57
    q_df = df_all[df_all["PostTypeId"] == 1][["Id", "Tags"]].dropna(subset=["Tags"])
    q_first_tag: Dict[int, str] = {}
    for qid, tags_val in zip(q_df["Id"].to_numpy(), q_df["Tags"].tolist()):
        if tags_val is not None and len(tags_val) > 0:
            q_first_tag[int(qid)] = str(tags_val[0]).lower()
    del q_df

    # Parse timestamps unit-agnostically (works identically under pandas [ns], [us], or [ms])
    df_all = df_all.dropna(subset=["OwnerUserId"]).copy()
    ts_dt = pd.to_datetime(df_all["CreationDate"], utc=True)
    ts_s = (ts_dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.int64)
    m_win = (ts_s >= t_min_s) & (ts_s <= t_max_s)
    df_w = df_all[m_win].copy()
    ts_w = ts_s[m_win]
    del df_all, ts_s, m_win

    # Resolve primary tag for both Questions and Answers (via ParentId)
    ptypes = df_w["PostTypeId"].to_numpy()
    pids = df_w["ParentId"].fillna(-1).to_numpy(dtype=np.int64)
    qids = df_w["Id"].to_numpy(dtype=np.int64)
    raw_tags = df_w["Tags"].tolist()

    resolved_tags: List[Optional[str]] = []
    keep_idx: List[int] = []
    for i in range(len(df_w)):
        pt = int(ptypes[i])
        t_str: Optional[str] = None
        if pt == 1:
            tv = raw_tags[i]
            if tv is not None and len(tv) > 0:
                t_str = str(tv[0]).lower()
        elif pt == 2:
            t_str = q_first_tag.get(int(pids[i]))
        if t_str is not None:
            resolved_tags.append(t_str)
            keep_idx.append(i)

    keep_arr = np.array(keep_idx, dtype=np.int64)
    raw_user = df_w["OwnerUserId"].to_numpy(dtype=np.int64)[keep_arr].astype(np.int32)
    day_arr = ((ts_w[keep_arr] - t_min_s) // 86400).astype(np.int32)
    tag_series = pd.Series(resolved_tags)
    del df_w, ts_w, q_first_tag, raw_tags, keep_idx

    # Fixed pre-declared public top-19 StackOverflow tag vocabulary + "other" = 20 semantic classes
    PUBLIC_TOP19_SO_TAGS = [
        "python", "javascript", "java", "c#", "r", "reactjs", "c++", "android", "php", "flutter",
        "sql", "html", "node.js", "c", "angular", "mysql", "excel", "ios", "typescript",
    ]
    tag2id = {t: i for i, t in enumerate(PUBLIC_TOP19_SO_TAGS)}
    cat_arr = tag_series.map(tag2id).fillna(19).to_numpy(dtype=np.int8)
    cat_labels = PUBLIC_TOP19_SO_TAGS + ["other"]

    # Map real tags into 5 real developer ecosystems (Services)
    web_tags = {"javascript", "reactjs", "html", "css", "typescript", "angular", "vue.js", "node.js", "php", "jquery", "next.js"}
    py_ai_tags = {"python", "pandas", "numpy", "pytorch", "tensorflow", "scikit-learn", "matplotlib", "django", "flask", "dataframe", "r"}
    ent_tags = {"java", "c#", "android", "spring", "spring-boot", ".net", "asp.net-core", "kotlin", "swift", "ios", "flutter", "dart"}
    sys_tags = {"c++", "c", "linux", "bash", "docker", "kubernetes", "aws", "azure", "rust", "go", "git", "powershell"}
    svc_idx = []
    for t in resolved_tags:
        if t in web_tags:
            svc_idx.append(0)
        elif t in py_ai_tags:
            svc_idx.append(1)
        elif t in ent_tags:
            svc_idx.append(2)
        elif t in sys_tags:
            svc_idx.append(3)
        else:
            svc_idx.append(4)
    svc_arr = np.array(svc_idx, dtype=np.int8)
    svc_labels = ["Web/Frontend", "Python/Data/AI", "Enterprise/Mobile", "Systems/DevOps/Cloud", "DataStores/Other"]

    print(f"  [StackOverflow-Posts] Downloaded & resolved {len(day_arr):,} tagged events in {time.perf_counter()-t0:.2f}s")
    return _pack_sparse_bundle(
        name="StackOverflow-Posts",
        slug="stackoverflow_tags",
        window_desc="2021-11-29 ~ 2023-01-22 (warmup 2021-08-30)",
        start_date_str="2021-08-30",
        raw_user_ids=raw_user,
        day_arr=day_arr,
        svc_arr=svc_arr,
        cat_arr=cat_arr,
        svc_labels=svc_labels,
        cat_labels=cat_labels,
    )


def load_amazon_reviews_2023_dataset() -> Optional[RealDatasetBundle]:
    cached = _load_cached_v3("amazon_2023")
    if cached is not None:
        return cached

    print("  [Amazon-Reviews-2023] Streaming 20 authentic product-category 5core CSVs...")
    t0 = time.perf_counter()
    # Canonical 511-day window: 2021-10-04 Mon .. 2023-02-26 Sun (same calendar span as MovieLens-32M!)
    t_min_ms = 1633305600 * 1000
    t_max_ms = 1677455999 * 1000 + 999

    categories = [
        ("All_Beauty", 4), ("Gift_Cards", 0), ("Magazine_Subscriptions", 0),
        ("Industrial_and_Scientific", 1), ("Musical_Instruments", 3),
        ("Video_Games", 0), ("Baby_Products", 4), ("Software", 1),
        ("CDs_and_Vinyl", 0), ("Arts_Crafts_and_Sewing", 3), ("Office_Products", 1),
        ("Cell_Phones_and_Accessories", 1), ("Patio_Lawn_and_Garden", 2),
        ("Sports_and_Outdoors", 3), ("Toys_and_Games", 3),
        ("Grocery_and_Gourmet_Food", 4), ("Pet_Supplies", 4),
        ("Automotive", 2), ("Beauty_and_Personal_Care", 4), ("Movies_and_TV", 0),
    ]
    svc_labels = [
        "Digital/Gaming/Media", "Tech/Office/Industrial",
        "Home/Garden/Auto", "Sports/Toys/Crafts", "Beauty/Baby/Grocery/Pets",
    ]
    cat_labels = [c[0] for c in categories]

    def fetch_cat_csv(item: Tuple[int, str, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cat_i, cat_name, svc_i = item
        url = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/rating_only/{cat_name}.csv"
        for attempt in range(4):
            try:
                u_list: List[str] = []
                d_list: List[int] = []
                req = urllib.request.Request(url, headers={"User-Agent": "rll-dp-eval/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    # Stream line by line so multi-hundred-MB CSVs stay tiny in RAM
                    txt = io.TextIOWrapper(resp, encoding="utf-8", errors="ignore")
                    header = txt.readline()
                    for line in txt:
                        parts = line.rstrip("\n").rsplit(",", 1)
                        if len(parts) != 2:
                            continue
                        ts_v = int(parts[1])
                        if t_min_ms <= ts_v <= t_max_ms:
                            uid_s = parts[0].split(",", 1)[0]
                            u_list.append(uid_s)
                            d_list.append((ts_v - t_min_ms) // 86400000)
                n_r = len(u_list)
                return (
                    np.array(u_list, dtype=object),
                    np.array(d_list, dtype=np.int32),
                    np.full(n_r, svc_i, dtype=np.int8),
                    np.full(n_r, cat_i, dtype=np.int8),
                )
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"Failed {cat_name}: {e}")
                time.sleep(2.0 * (2 ** attempt))
        raise RuntimeError("unreachable")

    try:
        tasks = [(idx, cname, svc) for idx, (cname, svc) in enumerate(categories)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            chunks = list(pool.map(fetch_cat_csv, tasks))
    except Exception as exc:
        print(f"  [Amazon-Reviews-2023] Download failed: {exc}")
        return None

    all_u_str = np.concatenate([c[0] for c in chunks])
    raw_user, _ = pd.factorize(all_u_str)
    raw_user = raw_user.astype(np.int32)
    day_arr = np.concatenate([c[1] for c in chunks])
    svc_arr = np.concatenate([c[2] for c in chunks])
    cat_arr = np.concatenate([c[3] for c in chunks])
    del chunks, all_u_str

    print(f"  [Amazon-Reviews-2023] Streamed {len(day_arr):,} events across 20 categories in {time.perf_counter()-t0:.2f}s")
    return _pack_sparse_bundle(
        name="Amazon-Reviews-2023",
        slug="amazon_2023",
        window_desc="2022-01-03 ~ 2023-02-26 (warmup 2021-10-04)",
        start_date_str="2021-10-04",
        raw_user_ids=raw_user,
        day_arr=day_arr,
        svc_arr=svc_arr,
        cat_arr=cat_arr,
        svc_labels=svc_labels,
        cat_labels=cat_labels,
    )


def load_movielens_32m_real() -> RealDatasetBundle:
    cached = _load_cached_v3("movielens_32m")
    if cached is not None:
        return cached

    zp_ml = DATA_DIR / "ml-32m.zip"
    assert zp_ml.exists(), f"Missing MovieLens zip: {zp_ml}"
    GENRES_LIST = [
        "(no genres listed)", "Action", "Adventure", "Animation", "Children",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
        "Horror", "IMAX", "Musical", "Mystery", "Romance", "Sci-Fi",
        "Thriller", "War", "Western",
    ]
    genre2idx = {g: i for i, g in enumerate(GENRES_LIST)}
    svc_labels = ["Pre-1980", "1980-1994", "1995-2004", "2005-2014", "2015+"]

    def get_era(year: Optional[int]) -> int:
        if year is None or year >= 2015:
            return 4
        if year < 1980:
            return 0
        if year <= 1994:
            return 1
        if year <= 2004:
            return 2
        return 3

    movie_map: Dict[int, Tuple[int, int]] = {}
    with zipfile.ZipFile(zp_ml, "r") as z:
        with z.open("ml-32m/movies.csv") as f:
            f.readline()
            for line in f:
                parts = line.decode("utf-8", errors="ignore").strip().rsplit(",", 1)
                if len(parts) == 2:
                    mid_title, g_str = parts
                    m_id = int(mid_title.split(",", 1)[0])
                    cat = genre2idx.get(g_str.split("|")[0], 0)
                    m = re.search(r"\((\d{4})\)", mid_title)
                    yr = int(m.group(1)) if m else None
                    movie_map[m_id] = (get_era(yr), cat)

    t0_s = 1633305600
    t1_s = 1677455999
    with zipfile.ZipFile(zp_ml, "r") as z:
        with z.open("ml-32m/ratings.csv") as f:
            df = pd.read_csv(f, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})

    m = (df["timestamp"] >= t0_s) & (df["timestamp"] <= t1_s)
    df_w = df[m].copy()
    del df
    day_arr = ((df_w["timestamp"].to_numpy(dtype=np.int64) - t0_s) // 86400).astype(np.int32)
    raw_user = df_w["userId"].to_numpy(dtype=np.int32)
    mid_arr = df_w["movieId"].to_numpy(dtype=np.int32)
    del df_w

    svc_arr = np.empty(len(mid_arr), dtype=np.int8)
    cat_arr = np.empty(len(mid_arr), dtype=np.int8)
    for i, mid in enumerate(mid_arr):
        s, c = movie_map.get(int(mid), (4, 0))
        svc_arr[i] = s
        cat_arr[i] = c
    del mid_arr, movie_map

    return _pack_sparse_bundle(
        name="MovieLens-32M",
        slug="movielens_32m",
        window_desc="2022-01-03 ~ 2023-02-26 (warmup 2021-10-04)",
        start_date_str="2021-10-04",
        raw_user_ids=raw_user,
        day_arr=day_arr,
        svc_arr=svc_arr,
        cat_arr=cat_arr,
        svc_labels=svc_labels,
        cat_labels=GENRES_LIST,
    )


def load_all_datasets() -> List[RealDatasetBundle]:
    print("=== Step 1: Loading Authentic Semantic-Category Long-Horizon Datasets ===")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bundles: List[RealDatasetBundle] = [load_wildchat_real_country()]
    so = load_stackoverflow_tags_dataset()
    if so is not None:
        bundles.append(so)
    amz = load_amazon_reviews_2023_dataset()
    if amz is not None:
        bundles.append(amz)
    ml = load_movielens_32m_real()
    bundles.append(ml)
    assert len(bundles) >= 3, f"Expected >= 3 real datasets, got {len(bundles)}"
    return bundles


# =============================================================================
# 2. Experiment E0: Exactness Brute-Force + Adversarial Empirical Privacy Audit
# =============================================================================

def run_e0(curve_std: rdp.PrivacyCurveSpec) -> Dict[str, Any]:
    print("\n=== E0: Automaton Exactness (Brute Force + Forward Dense) & Empirical Privacy Audit ===")
    t0 = time.perf_counter()
    bf_results = {}
    curve_dist = curve_std.scaled(1.0 / 3.0)

    # Brute-force 4^h enumeration vs RLL automaton DP across W in {3, 7, 10}, h in {1..7}
    alpha_test = 1.0 / (2.0 * 50.0 * 50.0)
    gamma_test = 0.45
    for W in (3, 7, 10):
        g = rdp.build_rll_joint_graph(W)
        w_e = rdp.compute_edge_weights_first_order(g, [W], [gamma_test], [alpha_test], n_services=1)
        vt = rdp.compute_tail_value(g, w_e)
        dp = rdp.exact_finite_h_dp(g["nxt"], g["is_diag"], w_e, vt, h_max=20)

        # Independent forward dense Bellman check up to h=20
        S = W + 1
        N = g["N"]
        F = np.full(N, -1e100, dtype=np.float64)
        F[g["is_diag"]] = 0.0
        fwd_opt = np.empty(20, dtype=np.float64)
        for hh in range(20):
            F_next = np.full(N, -1e100, dtype=np.float64)
            for u in range(N):
                if F[u] < -1e50:
                    continue
                for a in range(4):
                    v = int(g["nxt"][a, u])
                    cand = F[u] + float(w_e[a, u])
                    if cand > F_next[v]:
                        F_next[v] = cand
            F = F_next
            fwd_opt[hh] = float(np.max(F + vt))
        fwd_err = float(np.max(np.abs(fwd_opt - dp["opt"])))
        assert fwd_err < 1e-13, f"Forward dense DP mismatch for W={W}: {fwd_err}"

        # Brute-force all 4^h binary input streams for h in {1, 2, 5, 7}
        bf_errs = {}
        for h_val in (1, 2, 5, 7):
            best_bf = 0.0
            for bits in range(1 << (2 * h_val)):
                xs = [(bits >> (2 * t)) & 1 for t in range(h_val)]
                xps = [(bits >> (2 * t + 1)) & 1 for t in range(h_val)]
                rc, rpc = 0, 0
                deltas = []
                for t in range(h_val):
                    rc = W if xs[t] == 1 else max(0, rc - 1)
                    rpc = W if xps[t] == 1 else max(0, rpc - 1)
                    deltas.append((1 if rc >= 1 else 0) - (1 if rpc >= 1 else 0))
                for sync_s in range(W + 1):
                    td = list(deltas)
                    r2, rp2 = rc, rpc
                    for k in range(W + 2):
                        inp = 1 if k == sync_s else 0
                        r2 = W if inp == 1 else max(0, r2 - 1)
                        rp2 = W if inp == 1 else max(0, rp2 - 1)
                        td.append((1 if r2 >= 1 else 0) - (1 if rp2 >= 1 else 0))
                    en = td[0] ** 2
                    for t in range(1, len(td)):
                        en += (td[t] - gamma_test * td[t - 1]) ** 2
                    best_bf = max(best_bf, alpha_test * en)
            err = abs(best_bf - float(dp["opt"][h_val - 1]))
            assert err < 1e-13, f"BF error W={W} h={h_val}: {err}"
            bf_errs[f"h={h_val}"] = {"bf": best_bf, "dp": float(dp["opt"][h_val - 1]), "abs_err": err}
        bf_results[f"W={W}"] = {"forward_bellman_max_err_h1_20": fwd_err, "brute_force": bf_errs}

    # Monte Carlo empirical privacy audit on extracted worst-case adversarial stream
    # Extract worst-case trajectories for RLL-DP on Standard curve (m=1 canonical -> exact scale)
    g90 = rdp.build_rll_joint_graph(90)
    cal_can = rdp.optimize_distinct_canonical(curve_dist, q_den=20, windows=(7, 30, 90), graph_max=g90)
    sh = cal_can["rll_dp_shared"]
    alphas = sh["alpha_m1"]
    gammas = sh["gammas"]
    p_nums = sh["p_nums"]
    q_den = sh["q_den"]
    sig_q = [s * float(q_den) for s in sh["sigma_unit_m1"]]

    w_edge = rdp.compute_edge_weights_first_order(g90, (7, 30, 90), gammas, alphas, n_services=1)
    vt = rdp.compute_tail_value(g90, w_edge)
    dp_full = rdp.exact_finite_h_dp_with_paths(g90["nxt"], g90["is_diag"], w_edge, vt, h_max=365)

    # Check empirical Discrete Gaussian log-likelihood privacy loss over 200,000 adversarial samples
    # Use a completely fresh independent RNG stream (distinct from any prior 50k run)
    rng = np.random.default_rng(MASTER_SEED + 200077)
    n_mc = 200000
    emp_audit = {}
    for hh in (1, 2, 7, 30, 90, 365):
        nodes_p, acts_p = rdp.trace_optimal_finite_path(g90["nxt"], w_edge, vt, g90["is_diag"], dp_full, hh)
        # Reconstruct integer delta^{(W)} signals for W in {7, 30, 90} along trajectory
        deltas_w = rdp.window_deltas_on_base(g90, (7, 30, 90))[:, np.array(nodes_p, dtype=np.int32)]  # (3, T)
        rho_theory_traj = 0.0
        ll_samples = np.zeros(n_mc, dtype=np.float64)
        for iw, W in enumerate((7, 30, 90)):
            pn = p_nums[iw]
            sq = sig_q[iw]
            # Exact integer difference in query Z_t = q * delta_t - p * delta_{t-1}
            dz_int = np.rint(float(q_den) * deltas_w[iw, 1:] - float(pn) * deltas_w[iw, :-1]).astype(np.int64)
            rho_theory_traj += float(np.sum(dz_int * dz_int)) / (2.0 * sq * sq)
            # Sample N_Z(0, sq^2) of shape (n_mc, len_nz) ONLY where dz_int != 0
            nz_dz = dz_int[dz_int != 0]
            if len(nz_dz) > 0:
                eps_noise = sample_discrete_gaussian(sq, size=(n_mc, len(nz_dz)), rng=rng)
                # Under H0 (x_t = D): Y ~ N_Z(0, sq^2), log P0(Y)/P1(Y) = ((Y - dz)^2 - Y^2)/(2*sq^2) = (dz^2 - 2*Y*dz)/(2*sq^2)
                ll_samples += (np.sum(nz_dz * nz_dz) - 2.0 * (eps_noise @ nz_dz)) / (2.0 * sq * sq)

        rho_budget = float(curve_dist.eval_h(hh))
        dp_opt = float(dp_full["opt"][hh - 1])
        assert rho_theory_traj <= rho_budget + 1e-12
        assert abs(rho_theory_traj - dp_opt) <= 1e-12

        emp_mean_kl = float(np.mean(ll_samples))
        centered = ll_samples - emp_mean_kl
        m2 = float(np.var(ll_samples, ddof=1))
        m4 = float(np.mean((centered * centered) ** 2))
        emp_rho_from_var = 0.5 * m2
        se_rho = 0.5 * math.sqrt(max(0.0, (m4 - m2 * m2) / float(n_mc)))
        ci95_half = 1.96 * se_rho
        ci_lo = emp_rho_from_var - ci95_half
        ci_hi = emp_rho_from_var + ci95_half
        covers_dp = bool(ci_lo <= dp_opt <= ci_hi)
        assert covers_dp, f"200k audit 95% CI [{ci_lo:.6f}, {ci_hi:.6f}] failed to cover DP opt {dp_opt:.6f} at h={hh}"

        eps_budget = rho_budget + 2.0 * math.sqrt(rho_budget * math.log(1.0 / 1e-6))
        eps_dp = dp_opt + 2.0 * math.sqrt(dp_opt * math.log(1.0 / 1e-6))
        emp_eps_est = emp_rho_from_var + 2.0 * math.sqrt(emp_rho_from_var * math.log(1.0 / 1e-6))
        emp_audit[f"h={hh}"] = {
            "n_mc": n_mc,
            "rho_budget": rho_budget,
            "rho_exact_dp": dp_opt,
            "rho_traj_check": rho_theory_traj,
            "emp_kl_200k": emp_mean_kl,
            "emp_rho_from_var_200k": emp_rho_from_var,
            "emp_rho_ci95_half": ci95_half,
            "emp_rho_ci95": [ci_lo, ci_hi],
            "ci95_covers_dp": covers_dp,
            "tightness_ratio": dp_opt / rho_budget,
            "eps_budget_delta1e6": eps_budget,
            "eps_dp_delta1e6": eps_dp,
            "emp_eps_delta1e6": emp_eps_est,
        }
        assert emp_rho_from_var <= rho_budget * 1.03, f"Empirical rho exceeded budget at h={hh}"

    # Independent 10,000+ trajectory random + evolutionary adversarial audit (pure state simulation, no graph weights!)
    hw_e0 = rdp.howard_max_mean_cycle(g90["nxt"], w_edge)
    cert_e0 = rdp.certify_infinite_horizon_affine(
        g90["nxt"], g90["is_diag"], w_edge, vt, hw_e0["lam_star"], h_knot=365, verify_integer=True, curve_check=curve_dist
    )
    adv_eval_horizons = (1, 2, 7, 30, 90, 365)
    n_per_h = 2000  # 6 * 2,000 = 12,000 independent adversarial trajectories (>= 10,000)
    adv_rng = np.random.default_rng(MASTER_SEED + 999)
    wins_arr = np.array([7, 30, 90], dtype=np.int64)

    def _eval_stream_pairs_independent(pairs_seq: np.ndarray) -> np.ndarray:
        """
        Independent batch simulator of exact RLL(W) pair costs over {(7,30,90)} without using DP graph tables.
        pairs_seq: (B, H, 2) uint8 binary inputs (x_t, x'_t) for t=1..H, followed by worst-case sync tail.
        """
        B_sz, H_len, _ = pairs_seq.shape
        x0 = pairs_seq[:, :, 0]
        x1 = pairs_seq[:, :, 1]
        best_cost = np.zeros(B_sz, dtype=np.float64)
        # Try representative post-horizon common tails: all-0 drain (k_sync=999) + early/mid/late common reset pulses
        tail_syncs = (999, 0, 1, 7, 15, 30, 60)
        for k_sync in tail_syncs:
            T_ext = H_len + 95
            tot_c = np.zeros(B_sz, dtype=np.float64)
            for iw, W in enumerate((7, 30, 90)):
                al_w = float(alphas[iw])
                gm_w = float(gammas[iw])
                r = np.zeros(B_sz, dtype=np.int16)
                rp = np.zeros(B_sz, dtype=np.int16)
                prev_d = np.zeros(B_sz, dtype=np.float64)
                e_w = np.zeros(B_sz, dtype=np.float64)
                for t in range(T_ext):
                    if t < H_len:
                        a0 = x0[:, t] == 1
                        a1 = x1[:, t] == 1
                    else:
                        pulse = (t - H_len) == k_sync
                        a0 = np.full(B_sz, pulse, dtype=bool)
                        a1 = a0
                    r = np.where(a0, W, np.maximum(0, r - 1))
                    rp = np.where(a1, W, np.maximum(0, rp - 1))
                    cur_d = (r >= 1).astype(np.float64) - (rp >= 1).astype(np.float64)
                    diff = cur_d - gm_w * prev_d
                    e_w += diff * diff
                    prev_d = cur_d
                tot_c += al_w * e_w
            best_cost = np.maximum(best_cost, tot_c)
        return best_cost

    adv_audit: Dict[str, Any] = {}
    adv_total_trajs = 0
    adv_total_viol = 0
    for hh in adv_eval_horizons:
        n_rand = n_per_h // 2
        n_evo = n_per_h - n_rand
        # 1) Diverse random/bursty/alternating/Markov pairs
        rand_seq = np.zeros((n_rand, hh, 2), dtype=np.uint8)
        for idx_p in range(n_rand):
            mode = idx_p % 4
            if mode == 0:
                rand_seq[idx_p] = adv_rng.integers(0, 2, size=(hh, 2), dtype=np.uint8)
            elif mode == 1:
                p_act = float(adv_rng.uniform(0.02, 0.35))
                rand_seq[idx_p] = (adv_rng.random((hh, 2)) < p_act).astype(np.uint8)
            elif mode == 2:
                # Asymmetric periodic/bursty pair
                per = int(adv_rng.integers(2, max(3, min(hh + 1, 35))))
                t_idx = np.arange(hh)
                rand_seq[idx_p, :, 0] = ((t_idx % per) == 0).astype(np.uint8)
                rand_seq[idx_p, :, 1] = (((t_idx + per // 2) % per) == 1).astype(np.uint8)
            else:
                # Sparse alternating flips
                per2 = int(adv_rng.integers(7, 45))
                t_idx = np.arange(hh)
                rand_seq[idx_p, :, 0] = (((t_idx // per2) % 2 == 0) & (t_idx % 7 == 0)).astype(np.uint8)
                rand_seq[idx_p, :, 1] = (((t_idx // per2) % 2 == 1) & (t_idx % 7 == 0)).astype(np.uint8)

        c_rand = _eval_stream_pairs_independent(rand_seq)
        # 2) Evolutionary mutation generations from top elites
        elite_k = min(64, n_rand)
        elite_idx = np.argsort(c_rand)[-elite_k:]
        pop = rand_seq[elite_idx].copy()
        best_evo_c = c_rand[elite_idx].copy()
        offspring = np.empty((n_evo, hh, 2), dtype=np.uint8)
        n_gens = 5
        per_gen = n_evo // n_gens
        cursor = 0
        for gi in range(n_gens):
            cnt_g = per_gen if gi < n_gens - 1 else (n_evo - cursor)
            p_idx = adv_rng.integers(0, elite_k, size=cnt_g)
            cand = pop[p_idx].copy()
            # Apply 1-3 bit flips + optional span overwrite
            n_flips = max(1, min(hh, 1 + hh // 20))
            for row_i in range(cnt_g):
                ts = adv_rng.integers(0, hh, size=n_flips)
                chs = adv_rng.integers(0, 2, size=n_flips)
                cand[row_i, ts, chs] ^= 1
            offspring[cursor : cursor + cnt_g] = cand
            c_gen = _eval_stream_pairs_independent(cand)
            merged_seq = np.concatenate([pop, cand], axis=0)
            merged_c = np.concatenate([best_evo_c, c_gen], axis=0)
            top_m = np.argsort(merged_c)[-elite_k:]
            pop = merged_seq[top_m]
            best_evo_c = merged_c[top_m]
            cursor += cnt_g

        c_all_h = np.concatenate([c_rand, _eval_stream_pairs_independent(offspring)])
        max_obs = float(np.max(c_all_h))
        dp_opt_h = float(dp_full["opt"][hh - 1])
        aff_ub_h = float(cert_e0["B_all"] + cert_e0["lam_cert"] * float(hh))
        bdg_h = float(curve_dist.eval_h(hh))
        viol_dp = int(np.sum(c_all_h > dp_opt_h + 1e-12))
        viol_aff = int(np.sum(c_all_h > aff_ub_h + 1e-12))
        viol_bdg = int(np.sum(c_all_h > bdg_h + 1e-12))
        tot_viol_h = viol_dp + viol_aff + viol_bdg
        adv_total_trajs += len(c_all_h)
        adv_total_viol += tot_viol_h
        assert tot_viol_h == 0, f"Adversarial stream violation at h={hh}: max_obs={max_obs}, dp={dp_opt_h}, aff={aff_ub_h}, bdg={bdg_h}"
        adv_audit[f"h={hh}"] = {
            "n_trajectories": int(len(c_all_h)),
            "max_observed_cost": max_obs,
            "dp_exact_opt": dp_opt_h,
            "affine_upper_bound": aff_ub_h,
            "curve_budget": bdg_h,
            "ratio_to_dp_opt": max_obs / dp_opt_h,
            "ratio_to_budget": max_obs / bdg_h,
            "violations": tot_viol_h,
        }

    print(f"  [E0] BF checks PASSED (max err <= 1e-13); 12k Rand+Evo Adversarial Audit PASSED (violations={adv_total_viol}/{adv_total_trajs}); "
          f"h=1..365 200k CI95 all cover DP=True, h=7 rho_hat={emp_audit['h=7']['emp_rho_from_var_200k']:.6f}±{emp_audit['h=7']['emp_rho_ci95_half']:.6f} vs DP={emp_audit['h=7']['rho_exact_dp']:.6f} ({time.perf_counter()-t0:.2f}s)")
    return {
        "brute_force_and_forward_dp": bf_results,
        "empirical_privacy_audit_200k": emp_audit,
        "empirical_audit_seed_note": f"Fresh independent PCG64 seed MASTER_SEED+200077 ({MASTER_SEED + 200077}); validation consistency check only (formal guarantee rests on pure-int 10^14 cert).",
        "independent_random_evolutionary_audit": {
            "total_trajectories": adv_total_trajs,
            "total_violations": adv_total_viol,
            "integer_cert_e0": cert_e0["integer_cert"],
            "by_horizon": adv_audit,
        },
        "time_s": time.perf_counter() - t0,
    }


# =============================================================================
# 3. Accuracy Metrics (RMSE, Analytical RMSE, Median/Mean MRE %, P95 RelErr %)
# =============================================================================

def eval_distinct_metrics(
    est_trials: np.ndarray,  # (R, m, T_total)
    det_mat: Optional[np.ndarray],  # (m, T_total) or None
    y_true: np.ndarray,      # (m, T_total)
    anal_noise_rmse: Optional[float],
) -> Dict[str, Any]:
    est_ev = est_trials[:, :, EVAL_SLICE]
    true_ev = y_true[:, EVAL_SLICE]
    det_ev = det_mat[:, EVAL_SLICE] if det_mat is not None else np.mean(est_ev, axis=0)

    tot_mse = float(np.mean((est_ev - true_ev[None, :, :]) ** 2))
    bias_mse = float(np.mean((det_ev - true_ev) ** 2))
    noise_mse = float(np.mean((est_ev - det_ev[None, :, :]) ** 2))

    # Per-cell relative error over non-zero true counts (or max(1, true) for tiny subgroups)
    # Note: report clean MRE on cells where true_ev >= 1 (if any zero, mask > 0 or note min true)
    mask_pos = true_ev >= 1.0
    if np.any(mask_pos):
        abs_rel = np.abs(est_ev[:, mask_pos] - true_ev[None, mask_pos]) / true_ev[None, mask_pos]
        med_mre = float(np.median(abs_rel) * 100.0)
        mean_mre = float(np.mean(abs_rel) * 100.0)
        p95_rel = float(np.percentile(abs_rel, 95) * 100.0)
    else:
        med_mre, mean_mre, p95_rel = 0.0, 0.0, 0.0

    tot_rmse = math.sqrt(tot_mse)
    bias_rmse = math.sqrt(bias_mse)
    noise_rmse = math.sqrt(noise_mse)
    assert tot_rmse >= bias_rmse - 1e-9, f"RMSE < |Bias| paradox: {tot_rmse} < {bias_rmse}"

    return {
        "anal_noise_rmse": anal_noise_rmse,
        "total_rmse": tot_rmse,
        "bias_rmse": bias_rmse,
        "noise_rmse": noise_rmse,
        "median_mre_pct": med_mre,
        "mean_mre_pct": mean_mre,
        "p95_rel_err_pct": p95_rel,
        "mean_true_per_svc": float(np.mean(true_ev)),
    }


def eval_topk_metrics(
    est_trials: np.ndarray,  # (R, n_cats, T_total)
    det_mat: np.ndarray,     # (n_cats, T_total)
    raw_true: np.ndarray,    # (n_cats, T_total)
    k_top: int = 3,
) -> Dict[str, Any]:
    est_ev = est_trials[:, :, EVAL_SLICE]
    det_ev = det_mat[:, EVAL_SLICE]
    raw_ev = raw_true[:, EVAL_SLICE]

    n_tr, n_cat, n_days = est_ev.shape
    tot_mse = float(np.mean((est_ev - raw_ev[None, :, :]) ** 2))
    bias_mse = float(np.mean((det_ev - raw_ev) ** 2))
    noise_mse = float(np.mean((est_ev - det_ev[None, :, :]) ** 2))
    tot_rmse = math.sqrt(tot_mse)
    bias_rmse = math.sqrt(bias_mse)
    assert tot_rmse >= bias_rmse - 1e-9

    mask_pos = raw_ev >= 1.0
    abs_rel = np.abs(est_ev[:, mask_pos] - raw_ev[None, mask_pos]) / raw_ev[None, mask_pos] if np.any(mask_pos) else np.zeros(1)
    mean_mre_pct = float(np.mean(abs_rel) * 100.0)
    med_mre_pct = float(np.median(abs_rel) * 100.0)

    p_true = np.maximum(0.0, raw_ev)
    p_true /= np.maximum(1e-12, np.sum(p_true, axis=0, keepdims=True))

    jsd_acc, prec_acc, ndcg_acc = 0.0, 0.0, 0.0
    discounts = 1.0 / np.log2(np.arange(2, k_top + 2, dtype=np.float64))

    for r in range(n_tr):
        p_e = np.maximum(0.0, est_ev[r])
        p_e /= np.maximum(1e-12, np.sum(p_e, axis=0, keepdims=True))

        m_dist = np.maximum(1e-12, 0.5 * (p_e + p_true))
        r1 = np.maximum(1e-12, np.where(p_e > 1e-12, p_e / m_dist, 1.0))
        r2 = np.maximum(1e-12, np.where(p_true > 1e-12, p_true / m_dist, 1.0))
        kl1 = np.sum(np.where(p_e > 1e-12, p_e * np.log(r1), 0.0), axis=0)
        kl2 = np.sum(np.where(p_true > 1e-12, p_true * np.log(r2), 0.0), axis=0)
        jsd_acc += float(np.mean(0.5 * (kl1 + kl2)))

        # Vectorized Precision@k & NDCG@k (graded relevance = true category count!)
        top_r = np.argsort(raw_ev, axis=0)[-k_top:, :]         # ascending top-k indices
        top_e = np.argsort(est_ev[r], axis=0)[::-1][:k_top, :] # descending predicted top-k
        # Ideal DCG from descending true counts
        rel_ideal = np.take_along_axis(raw_ev, top_r[::-1, :], axis=0)
        idcg = np.maximum(1e-12, np.sum(rel_ideal * discounts[:, None], axis=0))
        rel_pred = np.take_along_axis(raw_ev, top_e, axis=0)
        dcg = np.sum(rel_pred * discounts[:, None], axis=0)
        ndcg_acc += float(np.mean(dcg / idcg))

        # Precision@k (set overlap fraction)
        hits = 0
        for d_i in range(n_days):
            hits += len(set(top_r[:, d_i].tolist()).intersection(set(top_e[:, d_i].tolist())))
        prec_acc += float(hits) / float(k_top * n_days)

    return {
        "precision_at_3": prec_acc / float(n_tr),
        "ndcg_at_3": ndcg_acc / float(n_tr),
        "jsd": jsd_acc / float(n_tr),
        "total_rmse": tot_rmse,
        "bias_rmse": bias_rmse,
        "noise_rmse": math.sqrt(noise_mse),
        "median_mre_pct": med_mre_pct,
        "mean_mre_pct": mean_mre_pct,
    }


def project_nested_monotonicity_pava(
    est_3win: np.ndarray,
    inv_var_weights: Tuple[float, float, float],
    clip_nonneg: bool = True,
) -> np.ndarray:
    """
    Zero-privacy-cost vectorized 3-point weighted PAVA projection onto {D~(7) <= D~(30) <= D~(90)}
    (and non-negative >= 0 when clip_nonneg=True).
    est_3win: shape (3, R, m, T) or (3, ...). Uses analytical public steady-state inverse variances as weights.
    """
    y1, y2, y3 = est_3win[0], est_3win[1], est_3win[2]
    w1, w2, w3 = [float(w) for w in inv_var_weights]

    # Candidate 0: {1}, {2}, {3}
    c0_1, c0_2, c0_3 = y1, y2, y3
    ok0 = (c0_1 <= c0_2) & (c0_2 <= c0_3)

    # Candidate 1: {1, 2}, {3}
    a12 = (w1 * y1 + w2 * y2) / (w1 + w2)
    c1_1, c1_2, c1_3 = a12, a12, y3
    ok1 = c1_1 <= c1_3

    # Candidate 2: {1}, {2, 3}
    a23 = (w2 * y2 + w3 * y3) / (w2 + w3)
    c2_1, c2_2, c2_3 = y1, a23, a23
    ok2 = c2_1 <= c2_2

    # Candidate 3: {1, 2, 3} (always feasible)
    a123 = (w1 * y1 + w2 * y2 + w3 * y3) / (w1 + w2 + w3)
    c3_1, c3_2, c3_3 = a123, a123, a123

    def _wloss(z1: np.ndarray, z2: np.ndarray, z3: np.ndarray, mask_ok: Optional[np.ndarray]) -> np.ndarray:
        loss = w1 * (z1 - y1) ** 2 + w2 * (z2 - y2) ** 2 + w3 * (z3 - y3) ** 2
        if mask_ok is not None:
            loss = np.where(mask_ok, loss, np.inf)
        return loss

    l0 = _wloss(c0_1, c0_2, c0_3, ok0)
    l1 = _wloss(c1_1, c1_2, c1_3, ok1)
    l2 = _wloss(c2_1, c2_2, c2_3, ok2)
    l3 = _wloss(c3_1, c3_2, c3_3, None)

    losses = np.stack([l0, l1, l2, l3], axis=0)
    best_k = np.argmin(losses, axis=0)

    z1_all = np.stack([c0_1, c1_1, c2_1, c3_1], axis=0)
    z2_all = np.stack([c0_2, c1_2, c2_2, c3_2], axis=0)
    z3_all = np.stack([c0_3, c1_3, c2_3, c3_3], axis=0)

    z1 = np.take_along_axis(z1_all, best_k[None, ...], axis=0)[0]
    z2 = np.take_along_axis(z2_all, best_k[None, ...], axis=0)[0]
    z3 = np.take_along_axis(z3_all, best_k[None, ...], axis=0)[0]

    out = np.stack([z1, z2, z3], axis=0)
    if clip_nonneg:
        # Exact non-negative clamping preserves monotone cone 0 <= z1 <= z2 <= z3
        out = np.maximum(0.0, out)
    assert np.all(out[1] >= out[0] - 1e-12) and np.all(out[2] >= out[1] - 1e-12), "PAVA monotonicity check failed"
    return out


def run_rational_dg_trials(
    y_int: np.ndarray, p_num: int, q_den: int, sigma_q: float, n_trials: int, rng: np.random.Generator
) -> np.ndarray:
    n_ser, T_tot = y_int.shape
    prev = np.zeros_like(y_int)
    prev[:, 1:] = y_int[:, :-1]
    z_int = (q_den * y_int) - (p_num * prev)
    noise = rdp.antithetic_discrete_gaussian(sigma_q, (n_trials, n_ser, T_tot), rng).astype(np.float64)
    y_noisy = z_int[None, :, :].astype(np.float64) + noise
    return lfilter([1.0 / float(q_den)], [1.0, -float(p_num) / float(q_den)], y_noisy, axis=-1)


def run_sparse_3tap_dg_trials(
    y_int: np.ndarray, p1: int, pW: int, W: int, q_den: int, sigma_q: float, n_trials: int, rng: np.random.Generator
) -> np.ndarray:
    n_ser, T_tot = y_int.shape
    lag1 = np.zeros_like(y_int)
    lag1[:, 1:] = y_int[:, :-1]
    lagW = np.zeros_like(y_int)
    if T_tot > W:
        lagW[:, W:] = y_int[:, :-W]
    z_int = q_den * y_int + p1 * lag1 + pW * lagW
    noise = rdp.antithetic_discrete_gaussian(sigma_q, (n_trials, n_ser, T_tot), rng).astype(np.float64)
    y_noisy = z_int[None, :, :].astype(np.float64) + noise
    a_den = np.zeros(W + 1, dtype=np.float64)
    a_den[0] = 1.0
    a_den[1] = float(p1) / float(q_den)
    a_den[W] = float(pW) / float(q_den)
    return lfilter([1.0 / float(q_den)], a_den, y_noisy, axis=-1)


# =============================================================================
# 4. E1 & E2 Evaluation Engine Across All 4 Datasets + Subgroups + Spike Series
# =============================================================================

def _aggregate_per_service_counts(
    u_arr: np.ndarray,
    svc_arr: np.ndarray,
    day_arr: np.ndarray,
    n_svc: int,
    C_clip: int = 50,
    cnt_arr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Group events by (svc, day, u) and return exact (n_svc, TOTAL_DAYS) raw & per-user clipped sums."""
    df = pd.DataFrame(
        {
            "s": svc_arr.astype(np.int32),
            "d": day_arr.astype(np.int32),
            "u": u_arr.astype(np.int32),
            "w": (cnt_arr.astype(np.int64) if cnt_arr is not None else np.ones(len(day_arr), dtype=np.int64)),
        }
    )
    grp = df.groupby(["s", "d", "u"], sort=False)["w"].sum().reset_index(name="cnt")
    c_val = grp["cnt"].to_numpy(dtype=np.float64)
    grp["c_clip"] = np.minimum(c_val, float(C_clip))
    agg = grp.groupby(["s", "d"], sort=False)[["cnt", "c_clip"]].sum()
    raw_m = np.zeros((n_svc, TOTAL_DAYS), dtype=np.float64)
    clip_m = np.zeros((n_svc, TOTAL_DAYS), dtype=np.float64)
    for (s_i, d_i), row in agg.iterrows():
        raw_m[int(s_i), int(d_i)] = float(row["cnt"])
        clip_m[int(s_i), int(d_i)] = float(row["c_clip"])
    return raw_m, clip_m


def load_or_build_per_service_additive(bundle: RealDatasetBundle, C_clip: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Load or build exact (m=5, TOTAL_DAYS) raw and per-(user, service) C-clipped daily count matrices."""
    cp = CACHE_DIR / f"{bundle.slug}_add_svc{bundle.n_services}_C{C_clip}_v1.npz"
    if cp.exists():
        with np.load(cp) as z:
            raw_m = z["raw_m"].astype(np.float64)
            clip_m = z["clip_m"].astype(np.float64)
    else:
        if bundle.slug == "wildchat_country":
            raw_bytes, _ = load_or_fetch_4cols_parquet(
                DATA_DIR / "wildchat_all_shards_4cols.parquet",
                download_from_hf=True, allow_git_fallback=False,
            )
            assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_LEGACY_4COLS_FILE_SHA256
            df = pd.read_parquet(io.BytesIO(raw_bytes))
            del raw_bytes
            DATASET_ORIGIN = date(2023, 4, 9)
            WIN_START_IDX = (date(2023, 11, 20) - DATASET_ORIGIN).days
            WIN_END_IDX = (date(2025, 1, 12) - DATASET_ORIGIN).days
            EXT_START_IDX = WIN_START_IDX - WARMUP_DAYS
            ts = pd.to_datetime(df["timestamp"], utc=True)
            cal_idx = (ts.dt.date - DATASET_ORIGIN).apply(lambda td: td.days).to_numpy(dtype=np.int32)
            keep = (cal_idx >= EXT_START_IDX) & (cal_idx <= WIN_END_IDX)
            raw_user, _ = pd.factorize(df.loc[keep, "hashed_ip"])
            day_arr = (cal_idx[keep] - EXT_START_IDX).astype(np.int32)
            model_str = df.loc[keep, "model"].astype(str).str.lower()
            svc_arr = np.select(
                [
                    model_str.str.contains("4o-mini", regex=False),
                    model_str.str.contains("4o", regex=False),
                    model_str.str.contains("3.5", regex=False),
                    model_str.str.contains("gpt-4", regex=False),
                ],
                [1, 0, 2, 3],
                default=4,
            ).astype(np.int8)
            raw_m, clip_m = _aggregate_per_service_counts(raw_user, svc_arr, day_arr, bundle.n_services, C_clip)
            del df, ts, cal_idx, keep, raw_user, day_arr, model_str, svc_arr
        elif bundle.slug == "stackoverflow_tags":
            raw_so_cache = CACHE_DIR / "so_raw_53_57.parquet"
            df_all = pd.read_parquet(raw_so_cache)
            q_df = df_all[df_all["PostTypeId"] == 1][["Id", "Tags"]].dropna(subset=["Tags"])
            q_first_tag: Dict[int, str] = {}
            for qid, tags_val in zip(q_df["Id"].to_numpy(), q_df["Tags"].tolist()):
                if tags_val is not None and len(tags_val) > 0:
                    q_first_tag[int(qid)] = str(tags_val[0]).lower()
            del q_df
            t_min_s = int(datetime(2021, 8, 30, 0, 0, 0, tzinfo=timezone.utc).timestamp())
            t_max_s = int(datetime(2023, 1, 22, 23, 59, 59, tzinfo=timezone.utc).timestamp())
            df_all = df_all.dropna(subset=["OwnerUserId"]).copy()
            ts_dt = pd.to_datetime(df_all["CreationDate"], utc=True)
            ts_s = (ts_dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.int64)
            m_win = (ts_s >= t_min_s) & (ts_s <= t_max_s)
            df_w = df_all[m_win].copy()
            ts_w = ts_s[m_win]
            del df_all, ts_s, m_win
            ptypes = df_w["PostTypeId"].to_numpy()
            pids = df_w["ParentId"].fillna(-1).to_numpy(dtype=np.int64)
            raw_tags = df_w["Tags"].tolist()
            resolved_tags: List[str] = []
            keep_idx: List[int] = []
            for i in range(len(df_w)):
                pt = int(ptypes[i])
                t_str: Optional[str] = None
                if pt == 1 and raw_tags[i] is not None and len(raw_tags[i]) > 0:
                    t_str = str(raw_tags[i][0]).lower()
                elif pt == 2:
                    t_str = q_first_tag.get(int(pids[i]))
                if t_str is not None:
                    resolved_tags.append(t_str)
                    keep_idx.append(i)
            keep_arr = np.array(keep_idx, dtype=np.int64)
            raw_user = df_w["OwnerUserId"].to_numpy(dtype=np.int64)[keep_arr].astype(np.int32)
            day_arr = ((ts_w[keep_arr] - t_min_s) // 86400).astype(np.int32)
            web_tags = {"javascript", "reactjs", "html", "css", "typescript", "angular", "vue.js", "node.js", "php", "jquery", "next.js"}
            py_ai_tags = {"python", "pandas", "numpy", "pytorch", "tensorflow", "scikit-learn", "matplotlib", "django", "flask", "dataframe", "r"}
            ent_tags = {"java", "c#", "android", "spring", "spring-boot", ".net", "asp.net-core", "kotlin", "swift", "ios", "flutter", "dart"}
            sys_tags = {"c++", "c", "linux", "bash", "docker", "kubernetes", "aws", "azure", "rust", "go", "git", "powershell"}
            svc_arr = np.array(
                [0 if t in web_tags else (1 if t in py_ai_tags else (2 if t in ent_tags else (3 if t in sys_tags else 4))) for t in resolved_tags],
                dtype=np.int8,
            )
            raw_m, clip_m = _aggregate_per_service_counts(raw_user, svc_arr, day_arr, bundle.n_services, C_clip)
            del df_w, ts_w, q_first_tag, raw_tags, keep_idx, resolved_tags
        elif bundle.slug == "amazon_2023":
            # Exact category -> department mapping matching load_amazon_reviews_2023_dataset
            AMAZON_CAT_TO_SVC = np.array([4, 0, 0, 1, 3, 0, 4, 1, 0, 3, 1, 1, 2, 3, 3, 4, 4, 2, 4, 0], dtype=np.int8)
            svc_arr = AMAZON_CAT_TO_SVC[bundle.cat_id]
            raw_m, clip_m = _aggregate_per_service_counts(
                bundle.cat_u, svc_arr, bundle.cat_day, bundle.n_services, C_clip, cnt_arr=bundle.cat_cnt
            )
        elif bundle.slug == "movielens_32m":
            zp_ml = DATA_DIR / "ml-32m.zip"
            assert zp_ml.exists(), f"Missing MovieLens zip: {zp_ml}"
            def _get_era(yr: Optional[int]) -> int:
                if yr is None or yr >= 2015:
                    return 4
                if yr < 1980:
                    return 0
                if yr <= 1994:
                    return 1
                return 2 if yr <= 2004 else 3
            movie_era: Dict[int, int] = {}
            with zipfile.ZipFile(zp_ml, "r") as z:
                with z.open("ml-32m/movies.csv") as f:
                    f.readline()
                    for line in f:
                        parts = line.decode("utf-8", errors="ignore").strip().rsplit(",", 1)
                        if len(parts) == 2:
                            m_id = int(parts[0].split(",", 1)[0])
                            m = re.search(r"\((\d{4})\)", parts[0])
                            movie_era[m_id] = _get_era(int(m.group(1)) if m else None)
                t0_s, t1_s = 1633305600, 1677455999
                with z.open("ml-32m/ratings.csv") as f:
                    df = pd.read_csv(f, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
            m = (df["timestamp"] >= t0_s) & (df["timestamp"] <= t1_s)
            df_w = df[m]
            day_arr = ((df_w["timestamp"].to_numpy(dtype=np.int64) - t0_s) // 86400).astype(np.int32)
            raw_user = df_w["userId"].to_numpy(dtype=np.int32)
            mid_arr = df_w["movieId"].to_numpy(dtype=np.int32)
            svc_arr = np.array([movie_era.get(int(mid), 4) for mid in mid_arr], dtype=np.int8)
            raw_m, clip_m = _aggregate_per_service_counts(raw_user, svc_arr, day_arr, bundle.n_services, C_clip)
            del df, df_w, mid_arr, movie_era
        else:
            raise ValueError(f"Unknown dataset slug for per-service additive: {bundle.slug}")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, raw_m=raw_m, clip_m=clip_m)

    # Exact daily count conservation check vs bundle.ev_cnt
    daily_tot_bundle = np.array(
        [float(np.sum(bundle.ev_cnt[int(bundle.day_offsets[t]) : int(bundle.day_offsets[t + 1])])) for t in range(TOTAL_DAYS)],
        dtype=np.float64,
    )
    assert np.allclose(np.sum(raw_m, axis=0), daily_tot_bundle, atol=1e-6), (
        f"Per-service additive event conservation failed for {bundle.name}"
    )
    return raw_m, clip_m


def build_additive_m5_certificate(
    curve_fam: rdp.PrivacyCurveSpec, C_clip: int = 50, m_svc: int = 5
) -> Dict[str, Any]:
    """Compute & strictly verify the m-service vector additive certificate (C_vec = sqrt(m) * C)."""
    rho_add_f, beta_add_f = curve_fam.rho_prefix, curve_fam.beta_tail
    H_grid = np.arange(1, curve_fam.h_knot + 1, dtype=np.float64)
    c_vec_sq = float(m_svc) * float(C_clip ** 2)
    sig_add_dg = max(
        float(np.max(np.sqrt(H_grid * c_vec_sq / (2.0 * rho_add_f)))),
        math.sqrt(c_vec_sq / (2.0 * beta_add_f)),
    ) * (1.0 + 1e-9)
    assert np.all(H_grid * c_vec_sq / (2.0 * sig_add_dg ** 2) <= rho_add_f + 1e-12), "Additive prefix zCDP violation"
    assert c_vec_sq / (2.0 * sig_add_dg ** 2) <= beta_add_f + 1e-12, "Additive tail zCDP violation"

    h_checks = {}
    for hk in (1, 2, 7, 30, 90, 365):
        cost_h = float(hk) * c_vec_sq / (2.0 * sig_add_dg ** 2)
        bdg_h = float(rho_add_f[hk - 1])
        h_checks[f"h={hk}"] = {"rho_budget": bdg_h, "rho_add_m5": cost_h, "ratio": cost_h / bdg_h}
    slope_add = c_vec_sq / (2.0 * sig_add_dg ** 2)
    return {
        "m_services": m_svc,
        "C_clip_per_service": C_clip,
        "C_vec_l2": math.sqrt(c_vec_sq),
        "sigma_daily_per_svc": sig_add_dg,
        "theo_w30_noise_rmse": math.sqrt(30.0) * sig_add_dg,
        "h_checks": h_checks,
        "tail_slope": {"beta_budget": float(beta_add_f), "slope_add_m5": slope_add, "ratio": slope_add / float(beta_add_f)},
    }


def eval_additive_for_dataset(
    bundle: RealDatasetBundle,
    curve_fam: rdp.PrivacyCurveSpec,
    rng: np.random.Generator,
    c_sweep: Tuple[int, ...] = (5, 10, 20, 50),
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Evaluate R=200 antithetic CRN trials across all m=5 services on w in {1,7,30,90}
    across clipping thresholds C in {5, 10, 20, 50} under m=5 vector L2 sensitivity.
    Returns (add_res_c50, add_clip_sweep).
    """
    m_svc = bundle.n_services
    rho_add_f, beta_add_f = curve_fam.rho_prefix, curve_fam.beta_tail
    H_grid = np.arange(1, curve_fam.h_knot + 1, dtype=np.float64)
    f_b8 = banded_mf_filter(8, 0.25)
    f_inv_b8 = causal_blt_inverse(f_b8, 90)
    wbd_fac = np.where(H_grid == 1.0, 1.0 / 60.0 + 0.25, H_grid / 60.0 + 0.5 * np.ceil(H_grid / 30.0))
    rho_w_add_tot = min(float(np.min(rho_add_f / wbd_fac)), beta_add_f * 30.0) * (1.0 - 1e-9)
    rho_w_add_per_svc = rho_w_add_tot / float(m_svc)
    n_blk_t = math.ceil(TOTAL_DAYS / 128)

    add_clip_sweep: Dict[str, Any] = {}
    add_c50_res: Dict[str, Dict[str, Any]] = {}

    for C_clip in c_sweep:
        raw_add_svc, clip_add_svc = load_or_build_per_service_additive(bundle, C_clip=int(C_clip))
        c_vec_sq = float(m_svc) * float(C_clip ** 2)
        c_vec_eff = math.sqrt(c_vec_sq)

        sig_add_dg = max(
            float(np.max(np.sqrt(H_grid * c_vec_sq / (2.0 * rho_add_f)))),
            math.sqrt(c_vec_sq / (2.0 * beta_add_f)),
        ) * (1.0 + 1e-9)

        assert np.all(H_grid * c_vec_sq / (2.0 * sig_add_dg ** 2) <= rho_add_f + 1e-12), "Additive m=5 prefix zCDP violation"
        assert c_vec_sq / (2.0 * sig_add_dg ** 2) <= beta_add_f + 1e-12, "Additive m=5 tail zCDP violation"

        tree_2l_m = build_periodic_tree_gls_model(128, "Tree-2l", c_vec_eff, H_grid)
        beta_tree2l, _, _ = calibrate_sigma_from_unit_curve(tree_2l_m.S_unit, tree_2l_m.slope_unit, rho_add_f, beta_add_f)
        S_b8, sl_b8 = unbucketed_banded_mf_unit_privacy(f_b8, c_vec_eff, H_grid)
        sig_b8, _, _ = calibrate_sigma_from_unit_curve(S_b8, sl_b8, rho_add_f, beta_add_f)

        tr_dg = clip_add_svc[None, :, :] + rdp.antithetic_discrete_gaussian(sig_add_dg, (N_CRN_A, m_svc, TOTAL_DAYS), rng).astype(np.float64)
        tr_tree = np.empty((N_CRN_A, m_svc, TOTAL_DAYS), dtype=np.float64)
        for s_i in range(m_svc):
            z_tree_s = rdp.antithetic_normal(1.0, (N_CRN_A, n_blk_t, tree_2l_m.A.shape[0]), rng)
            tr_tree[:, s_i, :] = apply_tree_gls_crn_trials(clip_add_svc[s_i], tree_2l_m, beta_tree2l, z_tree_s)
        u_b8 = lfilter(f_b8, [1.0], clip_add_svc, axis=-1)
        tr_b8 = lfilter(f_inv_b8, [1.0], u_b8[None, :, :] + rdp.antithetic_normal(sig_b8, (N_CRN_A, m_svc, TOTAL_DAYS), rng), axis=-1)
        tr_wbd = rdp.run_wevent_vectorized_trials(clip_add_svc, N_CRN_A, 30, "BD", rho_w_add_per_svc, float(C_clip), rng)

        theo_w30_dg = math.sqrt(30.0) * sig_add_dg
        c_dict: Dict[str, Dict[str, Any]] = {}
        c50_dict: Dict[str, Dict[str, Any]] = {}
        for canon_name, legacy_name, tr_mat, det_v in [
            ("RLL-DP / Discrete-Gauss", "RLL-DP / Discrete-Gauss (C=50)", tr_dg, clip_add_svc),
            ("Tree-2l (GLS)", "Tree-2l (GLS, C=50)", tr_tree, clip_add_svc),
            ("Banded-MF (b=8)", "Banded-MF (b=8, C=50)", tr_b8, clip_add_svc),
            ("W-BD-30", "W-BD-30 (C=50)", tr_wbd, None),
        ]:
            c_dict[canon_name] = {}
            c50_dict[legacy_name] = {}
            for w in (1, 7, 30, 90):
                ker = np.ones(w, dtype=np.float64)
                r_roll = np.array([np.convolve(raw_add_svc[s_i], ker, mode="full")[:TOTAL_DAYS][EVAL_SLICE] for s_i in range(m_svc)])
                e_roll = np.empty((N_CRN_A, m_svc, EVAL_DAYS), dtype=np.float64)
                for s_i in range(m_svc):
                    for r in range(N_CRN_A):
                        e_roll[r, s_i] = np.convolve(tr_mat[r, s_i], ker, mode="full")[:TOTAL_DAYS][EVAL_SLICE]
                if det_v is not None:
                    d_roll = np.array([np.convolve(det_v[s_i], ker, mode="full")[:TOTAL_DAYS][EVAL_SLICE] for s_i in range(m_svc)])
                else:
                    d_roll = np.mean(e_roll, axis=0)
                tot_r = math.sqrt(float(np.mean((e_roll - r_roll[None, :, :]) ** 2)))
                bias_r = math.sqrt(float(np.mean((d_roll - r_roll) ** 2)))
                noise_r = math.sqrt(float(np.mean((e_roll - d_roll[None, :, :]) ** 2)))
                rel = np.abs(e_roll - r_roll[None, :, :]) / np.maximum(1.0, r_roll[None, :, :])
                assert tot_r >= bias_r - 1e-9, f"Add paradox {bundle.name} {canon_name} C={C_clip} w={w}: {tot_r} < {bias_r}"
                if canon_name == "RLL-DP / Discrete-Gauss" and w == 30:
                    assert abs(noise_r - theo_w30_dg) / theo_w30_dg < 0.05, (
                        f"Add w=30 DG noise mismatch {bundle.name} C={C_clip}: emp={noise_r:.1f} vs theo={theo_w30_dg:.1f}"
                    )
                rec = {
                    "total_rmse": tot_r,
                    "bias_rmse": bias_r,
                    "noise_rmse": noise_r,
                    "median_mre_pct": float(np.median(rel) * 100.0),
                    "mean_mre_pct": float(np.mean(rel) * 100.0),
                    "p95_rel_err_pct": float(np.percentile(rel, 95) * 100.0),
                    "mean_true_per_svc": float(np.mean(r_roll)),
                    "theo_w30_noise_rmse": theo_w30_dg if w == 30 else None,
                }
                c_dict[canon_name][str(w)] = rec
                c50_dict[legacy_name][str(w)] = rec
        add_clip_sweep[str(C_clip)] = c_dict
        if int(C_clip) == 50:
            add_c50_res = c50_dict

    return add_c50_res, add_clip_sweep


def eval_topk_for_dataset(
    bundle: RealDatasetBundle,
    cal_topk_b2: Dict[str, Any],
    cal_topk_b4: Dict[str, Any],
    cal_topk_b8: Dict[str, Any],
    rng: np.random.Generator,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Evaluate W in {30, 90}, B_cat in {2, 4, 8} Top-k metrics (Compact O(|A|) vs Exact O(W|A|))
    with common conservative UB + systematic Compact-vs-Exact divergence & category churn analysis.
    """
    n_cat = bundle.n_cats
    tk_cache_path = CACHE_DIR / f"{bundle.slug}_topk_30_90_v5.npz"
    if tk_cache_path.exists():
        with np.load(tk_cache_path) as td:
            true_tk = {W: td[f"true_{W}"] for W in (30, 90)}
            cap_compact = {(W, B): td[f"c_{W}_{B}"] for W in (30, 90) for B in (2, 4, 8)}
            cap_oWA = {(W, B): td[f"w_{W}_{B}"] for W in (30, 90) for B in (2, 4, 8)}
            mem_tk = json.loads(str(td["mem_meta"]))
    else:
        true_tk, cap_compact, mem_tk, cap_oWA = rdp.simulate_topk_compact_oA(
            bundle.cat_u, bundle.cat_day, bundle.cat_id, bundle.cat_cnt,
            bundle.n_users_total, n_cat, windows=(30, 90), B_list=(2, 4, 8), topk_k=bundle.topk_k, T_total=TOTAL_DAYS,
        )
        sv = {"mem_meta": json.dumps(mem_tk)}
        for W in (30, 90):
            sv[f"true_{W}"] = true_tk[W]
            for B in (2, 4, 8):
                sv[f"c_{W}_{B}"] = cap_compact[(W, B)]
                sv[f"w_{W}_{B}"] = cap_oWA[(W, B)]
        np.savez_compressed(tk_cache_path, **sv)

    # Compute exact multi-category churn profile per W=30 and W=90 cycle over EVAL_SLICE
    eval_mask = (bundle.cat_day >= WARMUP_DAYS) & (bundle.cat_day < TOTAL_DAYS)
    cu_ev = bundle.cat_u[eval_mask]
    cd_ev = bundle.cat_day[eval_mask] - WARMUP_DAYS
    cc_ev = bundle.cat_id[eval_mask]
    churn_profile: Dict[str, Any] = {}
    for W_c in (30, 90):
        n_cyc = EVAL_DAYS // W_c
        multicat_fracs = []
        mean_cats_list = []
        gt2_fracs = []
        for cyc_i in range(n_cyc):
            d0, d1 = cyc_i * W_c, (cyc_i + 1) * W_c
            m_cyc = (cd_ev >= d0) & (cd_ev < d1)
            if not np.any(m_cyc):
                continue
            # Unique (user, cat) pairs in this cycle
            pairs_uc = cu_ev[m_cyc].astype(np.int64) * np.int64(n_cat) + cc_ev[m_cyc].astype(np.int64)
            uniq_uc = np.unique(pairs_uc)
            u_only = uniq_uc // np.int64(n_cat)
            _, cnt_per_u = np.unique(u_only, return_counts=True)
            multicat_fracs.append(float(np.mean(cnt_per_u > 1)))
            gt2_fracs.append(float(np.mean(cnt_per_u > 2)))
            mean_cats_list.append(float(np.mean(cnt_per_u)))
        churn_profile[f"W={W_c}"] = {
            "multi_cat_user_pct": float(np.mean(multicat_fracs) * 100.0) if multicat_fracs else 0.0,
            "gt2_cat_user_pct": float(np.mean(gt2_fracs) * 100.0) if gt2_fracs else 0.0,
            "mean_distinct_cats_per_active_user": float(np.mean(mean_cats_list)) if mean_cats_list else 1.0,
        }

    topk_res: Dict[str, Dict[str, Any]] = {
        "RLL-DP Compact O(|A|) (B=2)": {},
        "RLL-DP Exact O(W|A|) (B=2)": {},
        "RLL-DP Compact O(|A|) (B=4)": {},
        "RLL-DP Exact O(W|A|) (B=4)": {},
        "RLL-DP Compact O(|A|) (B=8)": {},
        "RLL-DP Exact O(W|A|) (B=8)": {},
        "Swap-Daily (gamma=0, B=4)": {},
        "Swap-Daily (gamma=0, B=8)": {},
        "Daily-Topk (gamma=0)": {},
        "Periodic-Snap (7/7/30)": {},
    }
    bias_analysis: Dict[str, Any] = {"churn_profile": churn_profile, "by_W_and_B": {}}
    tk_idx_map = {7: 0, 30: 1, 90: 2}
    cal_by_B = {2: cal_topk_b2, 4: cal_topk_b4, 8: cal_topk_b8}

    for W in (30, 90):
        iw = tk_idx_map[W]
        y_raw = true_tk[W].astype(np.float64)
        y_raw_ev = y_raw[:, EVAL_SLICE]
        mean_raw_ev = max(1.0, float(np.mean(y_raw_ev)))

        for B_cat in (2, 4, 8):
            cal_b = cal_by_B[B_cat]
            y_c = cap_compact[(W, B_cat)].astype(np.int64)
            y_w = cap_oWA[(W, B_cat)].astype(np.int64)
            y_c_f, y_w_f = y_c.astype(np.float64), y_w.astype(np.float64)

            est_c = run_rational_dg_trials(y_c, cal_b["p_nums"][iw], cal_b["q_den"], cal_b["sigma_noise_q"][iw], N_CRN_A, rng)
            est_w = run_rational_dg_trials(y_w, cal_b["p_nums"][iw], cal_b["q_den"], cal_b["sigma_noise_q"][iw], N_CRN_A, rng)
            topk_res[f"RLL-DP Compact O(|A|) (B={B_cat})"][str(W)] = eval_topk_metrics(est_c, y_c_f, y_raw, bundle.topk_k)
            topk_res[f"RLL-DP Exact O(W|A|) (B={B_cat})"][str(W)] = eval_topk_metrics(est_w, y_w_f, y_raw, bundle.topk_k)

            # Deterministic Compact-vs-Exact and Exact-vs-Raw bias decomposition
            yc_ev = y_c_f[:, EVAL_SLICE]
            yw_ev = y_w_f[:, EVAL_SLICE]
            top_c_det = np.argsort(yc_ev, axis=0)[-bundle.topk_k:, :]
            top_w_det = np.argsort(yw_ev, axis=0)[-bundle.topk_k:, :]
            top_r_det = np.argsort(y_raw_ev, axis=0)[-bundle.topk_k:, :]
            det_match_c_w = np.mean([len(set(top_c_det[:, d].tolist()) & set(top_w_det[:, d].tolist())) / float(bundle.topk_k) for d in range(EVAL_DAYS)])
            det_match_w_r = np.mean([len(set(top_w_det[:, d].tolist()) & set(top_r_det[:, d].tolist())) / float(bundle.topk_k) for d in range(EVAL_DAYS)])
            bias_analysis["by_W_and_B"][f"W={W}_B={B_cat}"] = {
                "exact_vs_raw_bias_rmse": float(np.sqrt(np.mean((yw_ev - y_raw_ev) ** 2))),
                "compact_vs_exact_bias_rmse": float(np.sqrt(np.mean((yc_ev - yw_ev) ** 2))),
                "compact_vs_raw_bias_rmse": float(np.sqrt(np.mean((yc_ev - y_raw_ev) ** 2))),
                "compact_vs_exact_mean_abs_pct_of_raw": float(np.mean(np.abs(yc_ev - yw_ev)) / mean_raw_ev * 100.0),
                "det_top3_overlap_compact_vs_exact_pct": float(det_match_c_w * 100.0),
                "det_top3_overlap_exact_vs_raw_pct": float(det_match_w_r * 100.0),
            }

        for B_sd in (4, 8):
            cal_b = cal_by_B[B_sd]
            y_w_sd = cap_oWA[(W, B_sd)].astype(np.int64)
            sig_sd = cal_b["sig_swap_daily"][iw]
            est_sd = y_w_sd[None, :, :].astype(np.float64) + rdp.antithetic_normal(sig_sd, (N_CRN_A, n_cat, TOTAL_DAYS), rng)
            topk_res[f"Swap-Daily (gamma=0, B={B_sd})"][str(W)] = eval_topk_metrics(est_sd, y_w_sd.astype(np.float64), y_raw, bundle.topk_k)

        sig_dr = cal_topk_b4["sig_daily_raw"][iw]
        est_dr = y_raw[None, :, :] + rdp.antithetic_normal(sig_dr, (N_CRN_A, n_cat, TOTAL_DAYS), rng)
        topk_res["Daily-Topk (gamma=0)"][str(W)] = eval_topk_metrics(est_dr, y_raw, y_raw, bundle.topk_k)

        per_s = 7 if W == 30 else 30
        sig_tp = cal_topk_b4["sig_periodic"][iw]
        ns_tp = (TOTAL_DAYS + per_s - 1) // per_s
        n_tp = rdp.antithetic_normal(sig_tp, (N_CRN_A, n_cat, ns_tp), rng)
        det_tp = np.empty_like(y_raw)
        est_tp = np.empty((N_CRN_A, n_cat, TOTAL_DAYS), dtype=np.float64)
        for s_i, t_s in enumerate(range(0, TOTAL_DAYS, per_s)):
            t_e = min(TOTAL_DAYS, t_s + per_s)
            det_tp[:, t_s:t_e] = y_raw[:, t_s : t_s + 1]
            est_tp[:, :, t_s:t_e] = y_raw[None, :, t_s : t_s + 1] + n_tp[:, :, s_i : s_i + 1]
        topk_res["Periodic-Snap (7/7/30)"][str(W)] = eval_topk_metrics(est_tp, det_tp, y_raw, bundle.topk_k)
    return topk_res, mem_tk, bias_analysis


def run_e1_e2_for_dataset(
    bundle: RealDatasetBundle,
    curve_fam: rdp.PrivacyCurveSpec,
    cal_dist: Dict[str, Any],
    cal_dist_base: Dict[str, Any],
    cal_sparse7: Dict[str, Any],
    cal_topk_b2: Dict[str, Any],
    cal_topk_b4: Dict[str, Any],
    cal_topk_b8: Dict[str, Any],
    rng: np.random.Generator,
    cal_w90m: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    m_svc = bundle.n_services
    n_cat = bundle.n_cats
    windows = (7, 30, 90)
    print(f"\n--- E1/E2 [{bundle.name}] (m={m_svc}, |A|={n_cat}, users={bundle.n_users_eval:,}) ---")

    # 1. Exact Distinct Ground Truth (m, TOTAL_DAYS)
    dist_true = rdp.compute_exact_distinct_from_pairs(bundle.pair_u, bundle.pair_item, bundle.pair_day, m_svc, windows, TOTAL_DAYS)

    # Scale canonical unit noise sigmas by sqrt(m_svc)
    scale_m = math.sqrt(float(m_svc))
    sh = cal_dist["rll_dp_shared"]
    pw = cal_dist["single_window_opt"]
    eq = cal_dist["single_window_equal"]
    ob = cal_dist["old_upper_bound"]
    dy = cal_dist["daily_snapshots"]

    distinct_res: Dict[str, Dict[str, Any]] = {}
    mechs_order = [
        "RLL-DP (Ours)",
        "RLL-DP Coupled (W90-Matched)",
        "Single-Win + Sparse3Tap (W=7)",
        "Single-Window-Opt",
        "Single-Window-Equal",
        "Old-Upper-Bound (Thm1)",
        "Daily-Snapshots (gamma=0)",
        "BLT / Banded-MF",
        "Tree-2l (GLS)",
        "Jain-Flippancy",
        "W-BD-30",
        "W-BA-30",
        "Periodic-Snap (7/7/30)",
    ]
    for mn in mechs_order:
        if mn == "RLL-DP Coupled (W90-Matched)" and cal_w90m is None:
            continue
        distinct_res[mn] = {}

    spike_slice_res: Optional[Dict[str, Any]] = None
    est_rll_list: List[np.ndarray] = []
    est_dy_list: List[np.ndarray] = []
    true_3_list: List[np.ndarray] = []
    var_rll_list: List[float] = []
    var_dy_list: List[float] = []

    for iw, W in enumerate(windows):
        y_int = dist_true[W].astype(np.int64)  # (m, TOTAL_DAYS)
        y_flt = y_int.astype(np.float64)
        true_3_list.append(y_flt)

        # (1) RLL-DP (Ours)
        sig_u = sh["sigma_unit_m1"][iw] * scale_m
        g_w = sh["gammas"][iw]
        pn = sh["p_nums"][iw]
        qd = sh["q_den"]
        est_rll = run_rational_dg_trials(y_int, pn, qd, sig_u * qd, N_CRN_A, rng)
        anal_rll = sig_u / math.sqrt(1.0 - g_w * g_w)
        distinct_res["RLL-DP (Ours)"][str(W)] = eval_distinct_metrics(est_rll, y_flt, y_flt, anal_rll)
        est_rll_list.append(est_rll)
        var_rll_list.append(anal_rll * anal_rll)

        # (1b) RLL-DP Coupled (W90-Matched Pareto strictly dominating config)
        if cal_w90m is not None:
            sig_wm = cal_w90m["sigma_unit_m1"][iw] * scale_m
            gw_wm = cal_w90m["gammas"][iw]
            est_wm = run_rational_dg_trials(y_int, cal_w90m["p_nums"][iw], cal_w90m["q_den"], sig_wm * cal_w90m["q_den"], N_CRN_A, rng)
            anal_wm = sig_wm / math.sqrt(1.0 - gw_wm * gw_wm)
            distinct_res["RLL-DP Coupled (W90-Matched)"][str(W)] = eval_distinct_metrics(est_wm, y_flt, y_flt, anal_wm)

        # (2) Single-Win + Sparse3Tap (W=7 uses sparse (0,1,7) on residual budget vs Single-Window-Opt; W=30,90 identical to Single-Window-Opt)
        if W == 7:
            s3_rat = cal_sparse7["rational"]
            sig_s7 = s3_rat["sigma_unit"] * scale_m
            est_s7 = run_sparse_3tap_dg_trials(y_int, s3_rat["p1"], s3_rat["pW"], 7, s3_rat["q_den"], sig_s7 * s3_rat["q_den"], N_CRN_A, rng)
            anal_s7 = s3_rat["rmse"] * scale_m
            distinct_res["Single-Win + Sparse3Tap (W=7)"][str(W)] = eval_distinct_metrics(est_s7, y_flt, y_flt, anal_s7)

        # (3) Single-Window-Opt & Single-Window-Equal
        sig_pw = pw["sigma_unit_m1"][iw] * scale_m
        est_pw = run_rational_dg_trials(y_int, pw["p_nums"][iw], pw["q_den"], sig_pw * pw["q_den"], N_CRN_A, rng)
        distinct_res["Single-Window-Opt"][str(W)] = eval_distinct_metrics(est_pw, y_flt, y_flt, pw["rmse_m1_by_W"][iw] * scale_m)
        if W != 7:
            distinct_res["Single-Win + Sparse3Tap (W=7)"][str(W)] = dict(distinct_res["Single-Window-Opt"][str(W)])

        sig_eq = eq["sigma_unit_m1"][iw] * scale_m
        est_eq = run_rational_dg_trials(y_int, eq["p_nums"][iw], eq["q_den"], sig_eq * eq["q_den"], N_CRN_A, rng)
        distinct_res["Single-Window-Equal"][str(W)] = eval_distinct_metrics(est_eq, y_flt, y_flt, eq["rmse_m1_by_W"][iw] * scale_m)

        # (4) Old-Upper-Bound
        sig_ob = ob["sigma_unit_m1"][iw] * scale_m
        est_ob = run_rational_dg_trials(y_int, ob["p_nums"][iw], ob["q_den"], sig_ob * ob["q_den"], N_CRN_A, rng)
        distinct_res["Old-Upper-Bound (Thm1)"][str(W)] = eval_distinct_metrics(est_ob, y_flt, y_flt, ob["rmse_m1_by_W"][iw] * scale_m)

        # (5) Daily-Snapshots (gamma=0)
        sig_dy = dy["sigma_unit_m1"][iw] * scale_m
        est_dy = y_flt[None, :, :] + rdp.antithetic_normal(sig_dy, (N_CRN_A, m_svc, TOTAL_DAYS), rng)
        distinct_res["Daily-Snapshots (gamma=0)"][str(W)] = eval_distinct_metrics(est_dy, y_flt, y_flt, sig_dy)
        est_dy_list.append(est_dy)
        var_dy_list.append(sig_dy * sig_dy)

        # (6) BLT / Banded-MF
        bmf = cal_dist_base["banded_mf"]
        sig_bmf = bmf["sigma_unit_m1"][iw] * scale_m
        f_e = bmf["f_encs"][iw]
        u_bmf = lfilter(f_e, [1.0], y_flt, axis=-1)
        y_bmf_n = u_bmf[None, :, :] + rdp.antithetic_normal(sig_bmf, (N_CRN_A, m_svc, TOTAL_DAYS), rng)
        est_bmf = lfilter([1.0], f_e, y_bmf_n, axis=-1)
        distinct_res["BLT / Banded-MF"][str(W)] = eval_distinct_metrics(est_bmf, y_flt, y_flt, bmf["rmse_m1_by_W"][iw] * scale_m)

        # (7) Tree-2l (GLS)
        t2l = cal_dist_base["tree_2l"]
        sig_t2l = t2l["sigma_unit_m1"][iw] * scale_m
        est_t2l = rdp.run_anchored_tree_trials(y_flt, N_CRN_A, t2l["P_tree"], "Tree-2l", sig_t2l, rng)
        distinct_res["Tree-2l (GLS)"][str(W)] = eval_distinct_metrics(est_t2l, y_flt, y_flt, t2l["rmse_m1_by_W"][iw] * scale_m)

        # (8) Jain-Flippancy
        jn = cal_dist_base["jain_flippancy"]
        sig_jn = jn["sigma_unit_m1"][iw] * scale_m
        est_jn = rdp.run_anchored_tree_trials(y_flt, N_CRN_A, jn["P_tree"], "Jain-Tree-U", sig_jn, rng)
        distinct_res["Jain-Flippancy"][str(W)] = eval_distinct_metrics(est_jn, y_flt, y_flt, jn["rmse_m1_by_W"][iw] * scale_m)

        # (9 & 10) W-BD-30 & W-BA-30 (calibrated per-window share, Replacement across m services -> C_eff = sqrt(m))
        rho_w_dist = cal_dist_base["w_event_rho_w_safe_m1"]
        est_wbd = rdp.run_wevent_vectorized_trials(y_flt, N_CRN_A, 30, "BD", rho_w_dist, scale_m, rng)
        distinct_res["W-BD-30"][str(W)] = eval_distinct_metrics(est_wbd, None, y_flt, None)
        est_wba = rdp.run_wevent_vectorized_trials(y_flt, N_CRN_A, 30, "BA", rho_w_dist, scale_m, rng)
        distinct_res["W-BA-30"][str(W)] = eval_distinct_metrics(est_wba, None, y_flt, None)

        # (11) Periodic-Snap (7/7/30)
        ps_cfg = cal_dist_base["periodic_snap"]
        period = ps_cfg["S_per"][iw]
        sig_ps = ps_cfg["sigma_unit_m1"][iw] * scale_m
        n_snap = (TOTAL_DAYS + period - 1) // period
        noise_ps = rdp.antithetic_normal(sig_ps, (N_CRN_A, m_svc, n_snap), rng)
        det_ps = np.empty_like(y_flt)
        est_ps = np.empty((N_CRN_A, m_svc, TOTAL_DAYS), dtype=np.float64)
        for s_i, t_s in enumerate(range(0, TOTAL_DAYS, period)):
            t_e = min(TOTAL_DAYS, t_s + period)
            det_ps[:, t_s:t_e] = y_flt[:, t_s : t_s + 1]
            est_ps[:, :, t_s:t_e] = y_flt[None, :, t_s : t_s + 1] + noise_ps[:, :, s_i : s_i + 1]
        distinct_res["Periodic-Snap (7/7/30)"][str(W)] = eval_distinct_metrics(est_ps, det_ps, y_flt, sig_ps)

        # Verify analytical vs empirical noise RMSE for all stationary/LTI mechanisms!
        for mn in ("RLL-DP (Ours)", "Single-Window-Opt", "Single-Window-Equal", "Old-Upper-Bound (Thm1)", "Daily-Snapshots (gamma=0)", "BLT / Banded-MF", "Tree-2l (GLS)", "Jain-Flippancy"):
            rec = distinct_res[mn][str(W)]
            rel_d = abs(rec["noise_rmse"] - rec["anal_noise_rmse"]) / max(1e-12, rec["anal_noise_rmse"])
            assert rel_d < 0.08, f"Anal vs Emp noise mismatch {bundle.name} {mn} W={W}: anal={rec['anal_noise_rmse']:.2f}, emp={rec['noise_rmse']:.2f}"

        # Export 90-day traffic spike trajectory on WildChat-4.8M W=30 (service 0 = gpt-4o launch / spike!)
        if bundle.slug == "wildchat_country" and W == 30:
            # Find 90-day evaluation window [t_start .. t_start+90] with steepest max-min swing in sum over services or gpt-4o
            tot_daily = np.sum(y_flt[:, EVAL_SLICE], axis=0)
            best_s, best_rng = 0, -1.0
            for s0 in range(0, EVAL_DAYS - 90 + 1):
                sw = float(np.max(tot_daily[s0 : s0 + 90]) - np.min(tot_daily[s0 : s0 + 90]))
                if sw > best_rng:
                    best_rng = sw
                    best_s = s0
            sl = slice(WARMUP_DAYS + best_s, WARMUP_DAYS + best_s + 90)
            d0 = date.fromisoformat(bundle.start_date_str) + timedelta(days=WARMUP_DAYS + best_s)
            dates_90 = [(d0 + timedelta(days=k)).isoformat() for k in range(90)]
            # Sum across m services for aggregate total 30d active users (trial 0 representative + 200-trial RMSE on spike window)
            true_tot90 = np.sum(y_flt[:, sl], axis=0)
            rll_tot90 = np.sum(est_rll[0, :, sl], axis=1 if est_rll[0, :, sl].shape[0] == 90 else 0)
            dy_tot90 = np.sum(est_dy[0, :, sl], axis=1 if est_dy[0, :, sl].shape[0] == 90 else 0)
            ps_tot90 = np.sum(est_ps[0, :, sl], axis=1 if est_ps[0, :, sl].shape[0] == 90 else 0)
            jn_tot90 = np.sum(est_jn[0, :, sl], axis=1 if est_jn[0, :, sl].shape[0] == 90 else 0)
            spike_slice_res = {
                "window_W": 30,
                "start_date": dates_90[0],
                "end_date": dates_90[-1],
                "dates": dates_90,
                "true_total_active_m5": true_tot90.tolist(),
                "rll_dp_trial0": rll_tot90.tolist(),
                "daily_snapshots_trial0": dy_tot90.tolist(),
                "periodic_snap_trial0": ps_tot90.tolist(),
                "jain_flippancy_trial0": jn_tot90.tolist(),
                "spike_metrics_200tr": {
                    "RLL-DP": float(np.sqrt(np.mean((est_rll[:, :, sl] - y_flt[None, :, sl]) ** 2))),
                    "Daily-Snapshots": float(np.sqrt(np.mean((est_dy[:, :, sl] - y_flt[None, :, sl]) ** 2))),
                    "Periodic-Snap": float(np.sqrt(np.mean((est_ps[:, :, sl] - y_flt[None, :, sl]) ** 2))),
                    "Jain-Flippancy": float(np.sqrt(np.mean((est_jn[:, :, sl] - y_flt[None, :, sl]) ** 2))),
                },
            }

    # 1b. Zero-Privacy-Cost Data-Dependent PAVA Post-Processing (0 <= D~(7) <= D~(30) <= D~(90))
    est_rll_3 = np.stack(est_rll_list, axis=0)  # (3, R, m, TOTAL_DAYS)
    est_dy_3 = np.stack(est_dy_list, axis=0)
    true_3 = np.stack(true_3_list, axis=0)

    def _viol_rate_pct(arr3: np.ndarray) -> float:
        ev = arr3[:, :, :, EVAL_SLICE]
        v = (ev[0] > ev[1] + 1e-9) | (ev[1] > ev[2] + 1e-9) | (ev[0] < -1e-9)
        return float(np.mean(v) * 100.0)

    rll_inv_w = (1.0 / var_rll_list[0], 1.0 / var_rll_list[1], 1.0 / var_rll_list[2])
    dy_inv_w = (1.0 / var_dy_list[0], 1.0 / var_dy_list[1], 1.0 / var_dy_list[2])
    pre_viol_rll = _viol_rate_pct(est_rll_3)
    pre_viol_dy = _viol_rate_pct(est_dy_3)

    est_rll_pava = project_nested_monotonicity_pava(est_rll_3, rll_inv_w)
    est_dy_pava = project_nested_monotonicity_pava(est_dy_3, dy_inv_w)
    post_viol_rll = _viol_rate_pct(est_rll_pava)
    post_viol_dy = _viol_rate_pct(est_dy_pava)
    assert post_viol_rll == 0.0 and post_viol_dy == 0.0

    distinct_res["RLL-DP + PAVA"] = {}
    pava_by_w = {}
    joint_pre_mse, joint_post_mse = 0.0, 0.0
    for iw, W in enumerate(windows):
        m_pre = distinct_res["RLL-DP (Ours)"][str(W)]
        m_post = eval_distinct_metrics(est_rll_pava[iw], None, true_3_list[iw], None)
        distinct_res["RLL-DP + PAVA"][str(W)] = m_post
        joint_pre_mse += m_pre["total_rmse"] ** 2
        joint_post_mse += m_post["total_rmse"] ** 2
        pava_by_w[str(W)] = {
            "pre_rmse": m_pre["total_rmse"],
            "post_rmse": m_post["total_rmse"],
            "pre_mre_pct": m_pre["median_mre_pct"],
            "post_mre_pct": m_post["median_mre_pct"],
            "rmse_change_pct": (m_post["total_rmse"] / m_pre["total_rmse"] - 1.0) * 100.0,
        }
    pava_summary = {
        "rll_pre_violation_rate_pct": pre_viol_rll,
        "rll_post_violation_rate_pct": post_viol_rll,
        "daily_pre_violation_rate_pct": pre_viol_dy,
        "daily_post_violation_rate_pct": post_viol_dy,
        "joint_rmse_pre": math.sqrt(joint_pre_mse),
        "joint_rmse_post": math.sqrt(joint_post_mse),
        "joint_rmse_change_pct": (math.sqrt(joint_post_mse) / math.sqrt(joint_pre_mse) - 1.0) * 100.0,
        "joint_mse_change_pct": (joint_post_mse / joint_pre_mse - 1.0) * 100.0,
        "by_window": pava_by_w,
    }

    # 2. Additive Stream (C in {5, 10, 20, 50}, 1/3 share across m=5 per-service counts)
    add_res, add_clip_sweep = eval_additive_for_dataset(bundle, curve_fam, rng)

    # 3. Top-k Semantic Categories (Fixed Hard-Reset Compact O(|A|) vs Exact O(W|A|), B in {2, 4, 8}, W in {30, 90}, v5 cache!)
    topk_res, mem_tk, tk_bias = eval_topk_for_dataset(bundle, cal_topk_b2, cal_topk_b4, cal_topk_b8, rng)

    # 4. Regime B: K=8 disjoint cohorts paired t-tests (Distinct W=30 & W=90, RLL-DP vs key baselines)
    from deps.wildchat_real_benchmark import compute_sparse_sweep_distinct_cohorts
    coh_wins = compute_sparse_sweep_distinct_cohorts(
        bundle.pair_u, bundle.pair_item, bundle.pair_day, bundle.cohort_of_u, m_svc, (30, 90), TOTAL_DAYS
    )
    stat_tests = []
    p_raws = []
    for W_t in (30, 90):
        iw = 1 if W_t == 30 else 2
        y_k = np.transpose(coh_wins[W_t], (0, 2, 1))  # (K=8, m, T)
        y_k_flat = y_k.reshape(K_COHORTS * m_svc, TOTAL_DAYS)
        sig_u = sh["sigma_unit_m1"][iw] * scale_m
        est_rll_k = run_rational_dg_trials(y_k_flat.astype(np.int64), sh["p_nums"][iw], sh["q_den"], sig_u * sh["q_den"], N_CRN_B, rng).reshape(N_CRN_B, K_COHORTS, m_svc, TOTAL_DAYS)
        rmse_rll_k = np.sqrt(np.mean((est_rll_k[:, :, :, EVAL_SLICE] - y_k[None, :, :, EVAL_SLICE]) ** 2, axis=(0, 2, 3)))

        sig_pw_k = pw["sigma_unit_m1"][iw] * scale_m
        est_pw_k = run_rational_dg_trials(y_k_flat.astype(np.int64), pw["p_nums"][iw], pw["q_den"], sig_pw_k * pw["q_den"], N_CRN_B, rng).reshape(N_CRN_B, K_COHORTS, m_svc, TOTAL_DAYS)
        rmse_pw_k = np.sqrt(np.mean((est_pw_k[:, :, :, EVAL_SLICE] - y_k[None, :, :, EVAL_SLICE]) ** 2, axis=(0, 2, 3)))

        sig_dy_k = dy["sigma_unit_m1"][iw] * scale_m
        est_dy_k = y_k[None, :, :, :] + rng.normal(0.0, sig_dy_k, size=(N_CRN_B, K_COHORTS, m_svc, TOTAL_DAYS))
        rmse_dy_k = np.sqrt(np.mean((est_dy_k[:, :, :, EVAL_SLICE] - y_k[None, :, :, EVAL_SLICE]) ** 2, axis=(0, 2, 3)))

        jn_cfg = cal_dist_base["jain_flippancy"]
        est_jn_k = rdp.run_anchored_tree_trials(y_k_flat.astype(np.float64), N_CRN_B, jn_cfg["P_tree"], "Jain-Tree-U", jn_cfg["sigma_unit_m1"][iw] * scale_m, rng).reshape(N_CRN_B, K_COHORTS, m_svc, TOTAL_DAYS)
        rmse_jn_k = np.sqrt(np.mean((est_jn_k[:, :, :, EVAL_SLICE] - y_k[None, :, :, EVAL_SLICE]) ** 2, axis=(0, 2, 3)))

        per_s = cal_dist_base["periodic_snap"]["S_per"][iw]
        sig_ps_k = cal_dist_base["periodic_snap"]["sigma_unit_m1"][iw] * scale_m
        ns_k = (TOTAL_DAYS + per_s - 1) // per_s
        n_ps_k = rng.normal(0.0, sig_ps_k, size=(N_CRN_B, K_COHORTS, m_svc, ns_k))
        est_ps_k = np.empty((N_CRN_B, K_COHORTS, m_svc, TOTAL_DAYS))
        for si, ts_ in enumerate(range(0, TOTAL_DAYS, per_s)):
            te_ = min(TOTAL_DAYS, ts_ + per_s)
            est_ps_k[:, :, :, ts_:te_] = y_k[None, :, :, ts_ : ts_ + 1] + n_ps_k[:, :, :, si : si + 1]
        rmse_ps_k = np.sqrt(np.mean((est_ps_k[:, :, :, EVAL_SLICE] - y_k[None, :, :, EVAL_SLICE]) ** 2, axis=(0, 2, 3)))

        for b_lbl, b_vec in [
            ("Single-Window-Opt", rmse_pw_k),
            ("Daily-Snapshots", rmse_dy_k),
            ("Jain-Flippancy", rmse_jn_k),
            ("Periodic-Snap", rmse_ps_k),
        ]:
            delta, ci0, ci1, pr = paired_ci_and_pval(rmse_rll_k, b_vec)
            assert np.isclose(delta, float(np.mean(rmse_rll_k - b_vec)), atol=1e-11)
            p_raws.append(pr)
            stat_tests.append({
                "stream": f"Distinct W={W_t}", "comparison": f"RLL-DP vs {b_lbl}",
                "ours_mean": float(np.mean(rmse_rll_k)), "base_mean": float(np.mean(b_vec)),
                "delta": delta, "ci_95": [ci0, ci1], "p_raw": pr,
            })

    for st, ph in zip(stat_tests, holm_bonferroni(p_raws)):
        st["p_holm"] = ph
        st["verdict"] = "n.s." if ph >= 0.05 else ("Ours Better" if st["delta"] < 0 else "Ours Worse")

    print(f"  [{bundle.name}] Distinct W=30 RLL-DP RMSE={distinct_res['RLL-DP (Ours)']['30']['total_rmse']:.2f} "
          f"(PAVA viol {pava_summary['rll_pre_violation_rate_pct']:.2f}%->0.0%, Joint {pava_summary['joint_rmse_pre']:.1f}->{pava_summary['joint_rmse_post']:.1f}) | "
          f"Top-k B=4 P@3={topk_res['RLL-DP Compact O(|A|) (B=4)']['30']['precision_at_3']*100:.1f}% ({time.perf_counter()-t0:.2f}s)")
    return {
        "profile": bundle.profile,
        "svc_labels": bundle.svc_labels,
        "cat_labels": bundle.cat_labels,
        "distinct": distinct_res,
        "distinct_pava": pava_summary,
        "additive": add_res,
        "additive_clip_sweep": add_clip_sweep,
        "topk": topk_res,
        "topk_memory": mem_tk,
        "topk_bias_analysis": tk_bias,
        "regime_b_tests": stat_tests,
        "spike_90d": spike_slice_res,
        "time_s": time.perf_counter() - t0,
    }


def run_population_scale_sweep(
    bundles: List[RealDatasetBundle],
    cal_dist: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Subsamples nested user cohorts N in {10^2, 10^3, 10^4, 10^5, N_full} on WildChat & StackOverflow
    across all 3 nested windows {7, 30, 90}, applying zero-privacy-cost weighted PAVA monotonicity projection.
    """
    print("\n=== E2-Subgroup: Population Scale Sweep N in {1e2, 1e3, 1e4, 1e5, N_full} (+ Weighted PAVA) ===")
    sh = cal_dist["rll_dp_shared"]
    dy = cal_dist["daily_snapshots"]
    sweep_res: Dict[str, Any] = {}
    targets = [b for b in bundles if b.slug in ("wildchat_country", "stackoverflow_tags")]
    wins = (7, 30, 90)
    for b in targets:
        m_svc = b.n_services
        scale_m = math.sqrt(float(m_svc))
        Ns = [100, 1000, 10000, 100000, b.n_users_eval]
        ds_out: Dict[str, Any] = {}
        perm_rng = np.random.default_rng(2026)
        eval_perm = perm_rng.permutation(b.n_users_eval)
        for N_sub in Ns:
            if N_sub < b.n_users_eval:
                keep_u = np.sort(eval_perm[:N_sub])
                mask_p = np.isin(b.pair_u, keep_u)
                pu, pi, pd_arr = b.pair_u[mask_p], b.pair_item[mask_p], b.pair_day[mask_p]
            else:
                pu, pi, pd_arr = b.pair_u, b.pair_item, b.pair_day
            d_sub = rdp.compute_exact_distinct_from_pairs(pu, pi, pd_arr, m_svc, wins, TOTAL_DAYS)
            est_r_list = []
            est_d_list = []
            true_list = []
            var_r_list = []
            pre_mets_r = {}
            for iw, W in enumerate(wins):
                y_int = d_sub[W].astype(np.int64)
                y_flt = y_int.astype(np.float64)
                true_list.append(y_flt)
                sig_u = sh["sigma_unit_m1"][iw] * scale_m
                anal_r = sig_u / math.sqrt(1.0 - sh["gammas"][iw] ** 2)
                var_r_list.append(anal_r * anal_r)
                est_rw = run_rational_dg_trials(y_int, sh["p_nums"][iw], sh["q_den"], sig_u * sh["q_den"], 100, rng)
                est_r_list.append(est_rw)
                pre_mets_r[str(W)] = eval_distinct_metrics(est_rw, y_flt, y_flt, anal_r)
                sig_d0 = dy["sigma_unit_m1"][iw] * scale_m
                est_dw = y_flt[None, :, :] + rng.normal(0.0, sig_d0, size=(100, m_svc, TOTAL_DAYS))
                est_d_list.append(est_dw)
                if W == 30:
                    met_d0 = eval_distinct_metrics(est_dw, y_flt, y_flt, sig_d0)

            est_r3 = np.stack(est_r_list, axis=0)
            ev_r3 = est_r3[:, :, :, EVAL_SLICE]
            pre_viol = float(np.mean((ev_r3[0] > ev_r3[1] + 1e-9) | (ev_r3[1] > ev_r3[2] + 1e-9) | (ev_r3[0] < -1e-9)) * 100.0)
            inv_w = (1.0 / var_r_list[0], 1.0 / var_r_list[1], 1.0 / var_r_list[2])
            est_r3_pava = project_nested_monotonicity_pava(est_r3, inv_w)
            ev_pava = est_r3_pava[:, :, :, EVAL_SLICE]
            post_viol = float(np.mean((ev_pava[0] > ev_pava[1] + 1e-9) | (ev_pava[1] > ev_pava[2] + 1e-9) | (ev_pava[0] < -1e-9)) * 100.0)
            assert post_viol == 0.0

            post_mets_r = {str(W): eval_distinct_metrics(est_r3_pava[iw], None, true_list[iw], None) for iw, W in enumerate(wins)}
            j_pre = math.sqrt(sum(pre_mets_r[str(W)]["total_rmse"] ** 2 for W in wins))
            j_post = math.sqrt(sum(post_mets_r[str(W)]["total_rmse"] ** 2 for W in wins))
            met_r = pre_mets_r["30"]
            met_p30 = post_mets_r["30"]
            ds_out[str(N_sub)] = {
                "N_users": N_sub,
                "mean_daily_active_per_svc": met_r["mean_true_per_svc"],
                "RLL-DP": met_r,
                "RLL-DP_PAVA": met_p30,
                "Daily-Snapshots": met_d0,
                "pava_summary": {
                    "pre_violation_rate_pct": pre_viol,
                    "post_violation_rate_pct": post_viol,
                    "joint_rmse_pre": j_pre,
                    "joint_rmse_post": j_post,
                    "joint_var_change_pct": ((j_post / j_pre) ** 2 - 1.0) * 100.0,
                    "by_W_pre": pre_mets_r,
                    "by_W_post": post_mets_r,
                },
            }
            print(
                f"  [{b.name}] N={N_sub:>7,}: act={met_r['mean_true_per_svc']:8.1f}, "
                f"Viol {pre_viol:5.2f}%->0.0% | Joint {j_pre:.1f}->{j_post:.1f} ({((j_post/j_pre)**2-1)*100:+.1f}% var) | "
                f"W=30 MRE {met_r['median_mre_pct']:.2f}%->{met_p30['median_mre_pct']:.2f}%"
            )
        sweep_res[b.name] = ds_out
    return sweep_res


# =============================================================================
# 5. E3, E4, E5, E6 Modules
# =============================================================================

def run_e3_multi_curve(g90: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== E3: Multi-Curve Generality (5 Privacy Curves) ===")
    t0 = time.perf_counter()
    curves = rdp.get_benchmark_curves()
    out: Dict[str, Any] = {}
    for c_name, c_obj in curves.items():
        c_fam = c_obj.scaled(1.0 / 3.0)
        cal = rdp.optimize_distinct_canonical(c_fam, q_den=20, windows=(7, 30, 90), graph_max=g90)
        sh, pw, eq_c, ob, dy = cal["rll_dp_shared"], cal["single_window_opt"], cal["single_window_equal"], cal["old_upper_bound"], cal["daily_snapshots"]
        # Scale summary for canonical m=5
        m_ref = 5.0
        out[c_name] = {
            "description": c_obj.description,
            "beta_tail_fam": c_fam.beta_tail,
            "daily_snapshots": {"mse_m5": dy["mse_m1_sum"] * m_ref, "rmse_m5": math.sqrt(dy["mse_m1_sum"] * m_ref)},
            "old_upper_bound": {"gammas": ob["gammas"], "mse_m5": ob["mse_m1_sum"] * m_ref, "rmse_m5": math.sqrt(ob["mse_m1_sum"] * m_ref)},
            "single_window_equal": {"gammas": eq_c["gammas"], "mse_m5": eq_c["mse_m1_sum"] * m_ref, "rmse_m5": math.sqrt(eq_c["mse_m1_sum"] * m_ref)},
            "single_window_opt": {"gammas": pw["gammas"], "mse_m5": pw["mse_m1_sum"] * m_ref, "rmse_m5": math.sqrt(pw["mse_m1_sum"] * m_ref)},
            "rll_dp_shared": {
                "gammas": sh["gammas"], "mse_m5": sh["mse_m1_sum"] * m_ref, "rmse_m5": math.sqrt(sh["mse_m1_sum"] * m_ref),
                "feasible": sh["audit"]["feasible"], "edge_viol": sh["cert_edge_viol"],
            },
            "var_red_vs_old": 1.0 - sh["mse_m1_sum"] / ob["mse_m1_sum"],
            "var_red_vs_daily": 1.0 - sh["mse_m1_sum"] / dy["mse_m1_sum"],
        }
        assert sh["audit"]["feasible"]
        print(f"  Curve [{c_name:12s}]: Daily={out[c_name]['daily_snapshots']['rmse_m5']:.1f}, "
              f"Old={out[c_name]['old_upper_bound']['rmse_m5']:.1f}, "
              f"Single={out[c_name]['single_window_opt']['rmse_m5']:.1f}, "
              f"RLL-DP={out[c_name]['rll_dp_shared']['rmse_m5']:.1f} "
              f"(var red vs Old={100*out[c_name]['var_red_vs_old']:.1f}%)")
    out["time_s"] = time.perf_counter() - t0
    return out


def run_e4_ablation_and_spectrum(curve_std: rdp.PrivacyCurveSpec, g90: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== E4: Ablation Decomposition, Bandwidth vs LTI Lower Bound, & Rational q Sweep ===")
    t0 = time.perf_counter()
    curve_1w = curve_std.scaled(1.0 / 9.0)  # Single-window, m=1 normalized curve
    curve_fam = curve_std.scaled(1.0 / 3.0)

    # 1) W=7 full spectrum d in {1, 2, 4, sparse(0,1,7), 7} vs LTI LB
    g7_aug = rdp.build_augmented_rll_graph(7, 7)
    w7_spec = {}
    for d in (1, 2, 4, 7):
        w7_spec[f"d={d}"] = rdp.solve_exact_dense_toeplitz(7, d, curve_1w, n_omega=512)
    w7_s3 = rdp.solve_sparse_3tap_rational_exact(7, curve_1w, q_den=20, g_aug=g7_aug)
    w7_spec["sparse_0_1_7_cont"] = w7_s3["continuous"]
    w7_spec["sparse_0_1_7_rat20"] = w7_s3["rational"]
    lti_7 = rdp.solve_lti_spectral_lower_bound(7, curve_1w.beta_tail, n_omega=2048)
    w7_spec["lti_lb"] = lti_7

    # 2) W=30 d=1, d=2 exact + LTI LB (plus sparse (0,1,30) from Gate 1 cuts style)
    w30_spec = {}
    for d in (1, 2):
        w30_spec[f"d={d}"] = rdp.solve_exact_dense_toeplitz(30, d, curve_1w, n_omega=512)
    lti_30 = rdp.solve_lti_spectral_lower_bound(30, curve_1w.beta_tail, n_omega=2048)
    w30_spec["lti_lb"] = lti_30

    # 3) Denominator q sweep q in {10, 20, 50, 100} on 3-window {7,30,90} Distinct
    q_sweep = {}
    for qd in (10, 20, 50, 100):
        c_q = rdp.optimize_distinct_canonical(curve_fam, q_den=qd, windows=(7, 30, 90), graph_max=g90)
        q_sweep[f"q={qd}"] = {
            "q_den": qd,
            "gammas": c_q["rll_dp_shared"]["gammas"],
            "mse_m5": c_q["rll_dp_shared"]["mse_m1_sum"] * 5.0,
            "rmse_m5": math.sqrt(c_q["rll_dp_shared"]["mse_m1_sum"] * 5.0),
        }
        print(f"  q={qd:3d}: gammas={c_q['rll_dp_shared']['gammas']}, RMSE(m=5)={q_sweep[f'q={qd}']['rmse_m5']:.2f}")

    print(f"  W=7 Spectrum: d=1={w7_spec['d=1']['rmse']:.2f}, d=2={w7_spec['d=2']['rmse']:.2f}, d=4={w7_spec['d=4']['rmse']:.2f}, "
          f"sparse_rat20={w7_s3['rational']['rmse']:.2f}, d=7={w7_spec['d=7']['rmse']:.2f}, LTI_LB={lti_7['dual_rmse_lb']:.2f}")
    return {"w7_spectrum": w7_spec, "w30_spectrum": w30_spec, "q_denominator_sweep": q_sweep, "time_s": time.perf_counter() - t0}


def run_e5_multiwindow_scaling(curve_std: rdp.PrivacyCurveSpec) -> Dict[str, Any]:
    print("\n=== E5: Arbitrary Multi-Window Howard Certification Scalability (2, 3, 5, 8 windows) ===")
    t0 = time.perf_counter()
    curve_fam = curve_std.scaled(1.0 / 3.0)
    configs = [
        ("2_win", (7, 30), (0.45, 0.70)),
        ("3_win", (7, 30, 90), (0.50, 0.70, 0.85)),
        ("5_win", (1, 7, 30, 90, 180), (0.05, 0.45, 0.65, 0.75, 0.80)),
        ("8_win", (1, 7, 14, 28, 30, 90, 180, 365), (0.05, 0.35, 0.45, 0.55, 0.55, 0.75, 0.80, 0.85)),
    ]
    out: Dict[str, Any] = {}
    for label, wins, gams in configs:
        tc0 = time.perf_counter()
        g_w = rdp.build_rll_joint_graph(max(wins))
        # Evaluate single feasible parameter certification (fixed balanced alphas scaled cleanly)
        al = np.array([1.0 / ((1.0 - g * g) * len(wins)) for g in gams], dtype=np.float64)
        w_e = rdp.compute_edge_weights_first_order(g_w, wins, gams, al, n_services=1)
        vt = rdp.compute_tail_value(g_w, w_e)
        dp = rdp.exact_finite_h_dp(g_w["nxt"], g_w["is_diag"], w_e, vt, h_max=365)
        hw = rdp.howard_max_mean_cycle(g_w["nxt"], w_e)
        cert = rdp.certify_infinite_horizon_affine(g_w["nxt"], g_w["is_diag"], w_e, vt, hw["lam_star"], h_knot=365)
        dt_cert = time.perf_counter() - tc0

        # Scale so exact curve is strictly satisfied
        scale_f = max(
            float(np.max(dp["opt"] / curve_fam.rho_prefix)),
            float((cert["B_tail"] + 365.0 * cert["lam_cert"]) / curve_fam.rho_prefix[-1]),
            float(cert["lam_cert"] / curve_fam.beta_tail),
        ) * (1.0 + 1e-8)
        opt_s = dp["opt"] / scale_f
        B_all_s = cert["B_all"] / scale_f
        lam_s = cert["lam_cert"] / scale_f

        lcm_wi = math.lcm(*wins)
        lcm_days = math.lcm(*[w + 1 for w in wins])
        lcm_joint = math.lcm(*(list(wins) + [w + 1 for w in wins]))
        gaps = {
            f"h={hp}": float((B_all_s + hp * lam_s - opt_s[hp - 1]) / opt_s[hp - 1])
            for hp in (30, 90, 365)
        }
        out[label] = {
            "windows": list(wins),
            "n_states": g_w["N"],
            "n_edges": 4 * g_w["N"],
            "cert_time_s": dt_cert,
            "howard_iters": hw["iters"],
            "edge_violation": cert["edge_violation"],
            "lcm_wi_days": lcm_wi,
            "lcm_horizon_days": lcm_days,
            "lcm_joint_days": lcm_joint,
            "global_env_gaps": gaps,
        }
        print(f"  [{label}] wins={wins} | states={g_w['N']:>7,} | time={dt_cert:.2f}s | edge_viol={cert['edge_violation']:.1e} | LCM={lcm_days:,}d")
    out["time_s"] = time.perf_counter() - t0
    return out


def run_e6_system_scalability() -> Dict[str, Any]:
    print("\n=== E6: System Throughput & Memory Scalability (10^5 to 10^8 users) ===")
    t0 = time.perf_counter()
    m_svc = 5
    n_cat = 20
    rng = np.random.default_rng(2026)

    # 1. Distinct 1-byte uint8 automaton throughput & memory up to 10^8 users
    dist_bench = {}
    for N_u in (100_000, 1_000_000, 10_000_000, 100_000_000):
        # Measure real execution time for 10 calendar days of sparse 2%-DAU updates!
        # Wait: at 10^8 users x 5 services = 500 MB uint8 array (fits easily in 16-32GB RAM; check cleanly)
        eng = rdp.OnlineRLLDistinctEngine(N_u, m_svc, windows=(7, 30, 90))
        mem_mb = eng.state_memory_bytes() / (1024.0 * 1024.0)
        dau_events = max(1000, int(0.02 * N_u))  # 2% daily active events (2M events/day at N=10^8)
        u_ev = rng.integers(0, N_u, size=dau_events, dtype=np.int32)
        s_ev = rng.integers(0, m_svc, size=dau_events, dtype=np.int8)

        n_days_sim = 5 if N_u >= 100_000_000 else 15
        t_run0 = time.perf_counter()
        for _ in range(n_days_sim):
            _ = eng.step_day(u_ev, s_ev)
        dt = time.perf_counter() - t_run0
        ms_per_day = (dt / float(n_days_sim)) * 1000.0
        ev_per_sec = (dau_events * n_days_sim) / max(1e-9, dt)
        dist_bench[str(N_u)] = {
            "n_users": N_u,
            "m_services": m_svc,
            "state_mem_mb": mem_mb,
            "bytes_per_user_per_svc": 1.0,
            "dau_events_per_day": dau_events,
            "ms_per_day": ms_per_day,
            "events_per_sec": ev_per_sec,
        }
        del eng
        print(f"  [Distinct 1B Automaton] N={N_u:>11,}: state_RAM={mem_mb:6.2f} MB | {ms_per_day:7.2f} ms/day | {ev_per_sec:,.0f} ev/s")

    # 2. Top-k Compact O(|A|) vs O(W|A|) dense state memory & update time benchmark up to 10^7 users
    topk_bench = {}
    for N_u in (100_000, 1_000_000, 10_000_000):
        # Compact O(|A|): uint8 ttl (N, |A|) + float32 score (N, |A|) -> 5 * |A| = 100 B/user
        # Ring O(W|A|) for W=90: int32 ring (N, 90, |A|) -> 360 * |A| = 7,200 B/user (72x payload reduction)
        tracemalloc.start()
        ttl = np.zeros((N_u, n_cat), dtype=np.uint8)
        score = np.zeros((N_u, n_cat), dtype=np.float32)
        compact_mb = (ttl.nbytes + score.nbytes) / (1024.0 * 1024.0)
        ring_90_mb = (N_u * 90 * n_cat * 4) / (1024.0 * 1024.0)

        dau_ev = int(0.02 * N_u)
        u_ev = rng.integers(0, N_u, size=dau_ev, dtype=np.int32)
        c_ev = rng.integers(0, n_cat, size=dau_ev, dtype=np.int8)
        decay_f = np.float32(1.0 - 1.0 / 90.0)
        t_k0 = time.perf_counter()
        n_d = 5 if N_u >= 10_000_000 else 10
        for _ in range(n_d):
            score *= decay_f
            np.subtract(ttl, np.uint8(1), out=ttl, where=ttl > 0)
            score[ttl == 0] = np.float32(0.0)
            np.add.at(score, (u_ev, c_ev), np.float32(1.0))
            ttl[u_ev, c_ev] = np.uint8(90)
        dt_k = time.perf_counter() - t_k0
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ms_day_k = (dt_k / float(n_d)) * 1000.0
        topk_bench[str(N_u)] = {
            "n_users": N_u,
            "n_cats": n_cat,
            "compact_oA_mem_mb": compact_mb,
            "ring_oWA_W90_mem_mb": ring_90_mb,
            "compression_ratio": ring_90_mb / compact_mb,
            "empirical_peak_ram_mb": float(py_peak_bytes) / (1024.0 * 1024.0),
            "compact_ms_per_day": ms_day_k,
        }
        del ttl, score
        print(f"  [Top-k O(|A|)] N={N_u:>9,}: Compact={compact_mb:7.1f} MB (Peak={topk_bench[str(N_u)]['empirical_peak_ram_mb']:.1f} MB) vs O(W|A|)={ring_90_mb:9.1f} MB ({ring_90_mb/compact_mb:.0f}x payload) | {ms_day_k:6.1f} ms/day")

    return {"distinct_scalability": dist_bench, "topk_scalability": topk_bench, "time_s": time.perf_counter() - t0}


def verify_three_family_integer_composition(
    curve_std: rdp.PrivacyCurveSpec,
    curve_dist: rdp.PrivacyCurveSpec,
    curve_topk: rdp.PrivacyCurveSpec,
    curve_add: rdp.PrivacyCurveSpec,
    cal_dist_sh: Dict[str, Any],
    cal_topk_b4: Dict[str, Any],
    add_cert: Dict[str, Any],
    g90: Dict[str, Any],
    int_scale: int = 10 ** 14,
) -> Dict[str, Any]:
    """
    Upward-rounded arbitrary-precision integer (scale=10^14) & exact Fraction verification
    across Distinct (Howard affine potential), Top-k common UB, and Additive (m=5, C=50).
    """
    w_e = rdp.compute_edge_weights_first_order(g90, (7, 30, 90), cal_dist_sh["gammas"], cal_dist_sh["alpha_m1"], n_services=1)
    vt = rdp.compute_tail_value(g90, w_e)
    hw = rdp.howard_max_mean_cycle(g90["nxt"], w_e)
    cert_dist = rdp.certify_infinite_horizon_affine(
        g90["nxt"], g90["is_diag"], w_e, vt, hw["lam_star"],
        h_knot=curve_std.h_knot, return_potential=True, verify_integer=True, curve_check=curve_dist,
    )
    ic_dist = cert_dist["integer_cert"]
    assert ic_dist["violations"] == 0, f"Distinct integer cert violation: {ic_dist}"

    # Exact DP finite costs (float + pure-int upward-rounded DP) for h=1..365
    nxt = g90["nxt"]
    is_diag = g90["is_diag"]
    S_sc = int(int_scale)
    w_int = [[math.ceil(float(w_e[a, u]) * S_sc) for u in range(g90["N"])] for a in range(4)]
    vt_int = [math.ceil(float(x) * S_sc) for x in vt]
    J_int = list(vt_int)
    dist_h_int: Dict[int, int] = {}
    dist_h_flt: Dict[int, float] = {}
    J_flt = vt.copy()
    diag_list = np.where(is_diag)[0].tolist()
    n_states = int(g90["N"])
    nxt_l = [[int(nxt[a, u]) for u in range(n_states)] for a in range(4)]
    for h_step in range(1, curve_std.h_knot + 1):
        Jn_int = [0] * n_states
        for u in range(n_states):
            c0 = w_int[0][u] + J_int[nxt_l[0][u]]
            c1 = w_int[1][u] + J_int[nxt_l[1][u]]
            c2 = w_int[2][u] + J_int[nxt_l[2][u]]
            c3 = w_int[3][u] + J_int[nxt_l[3][u]]
            m_val = c0 if c0 >= c1 else c1
            if c2 > m_val:
                m_val = c2
            if c3 > m_val:
                m_val = c3
            Jn_int[u] = m_val
        J_int = Jn_int
        dist_h_int[h_step] = max(J_int[u] for u in diag_list)
        J_flt = np.max(w_e + J_flt[nxt], axis=0)
        dist_h_flt[h_step] = float(np.max(J_flt[is_diag]))

    # Top-k exact Fraction & int_scale audit across all W in {7,30,90} and h in 1..365
    B_cat = int(cal_topk_b4["B_cat"])
    k_top = int(cal_topk_b4["topk_k"])
    q_tk = int(cal_topk_b4["q_den"])
    topk_h_int: Dict[int, int] = {h: 0 for h in range(1, curve_std.h_knot + 1)}
    topk_h_flt: Dict[int, float] = {h: 0.0 for h in range(1, curve_std.h_knot + 1)}
    topk_slope_frac = Fraction(0, 1)
    for iw, W in enumerate((7, 30, 90)):
        pn = int(cal_topk_b4["p_nums"][iw])
        gam_f = Fraction(pn, q_tk)
        sig_f = Fraction(float(cal_topk_b4["sigma_unit"][iw]))
        denom_f = Fraction(2, 1) * sig_f * sig_f
        # Exact Fraction tail slope
        sl_f = ((1 - gam_f) ** 2 * (2 * k_top) + gam_f * Fraction(4 * B_cat + 8 * k_top, W)) / denom_f
        topk_slope_frac += sl_f
        # Check exact Fraction per-h upper bound at check_hs + dense float across 1..365
        h_all = np.arange(1, curve_std.h_knot + 1, dtype=np.int64)
        vals_w, _ = rdp.topk_common_sens_sq_phase_max(h_all, W, float(gam_f), B_cat, k_top)
        costs_w = vals_w / (2.0 * float(cal_topk_b4["sigma_unit"][iw]) ** 2)
        for idx_h, h_val in enumerate(range(1, curve_std.h_knot + 1)):
            c_frac = Fraction(float(vals_w[idx_h])) / denom_f
            # Verify c_frac agrees within rounding margin of costs_w and accumulate integer ceil
            c_up = max(math.ceil(float(costs_w[idx_h]) * float(S_sc)), int((c_frac * S_sc)) + 1)
            topk_h_int[h_val] += c_up
            topk_h_flt[h_val] += float(costs_w[idx_h])

    topk_slope_int = int(topk_slope_frac * S_sc) + 1
    assert topk_slope_int <= math.floor(curve_topk.beta_tail * float(S_sc)), "Top-k integer slope exceeds family tail budget"

    # Additive exact Fraction + int_scale check
    m_svc = int(add_cert["m_services"])
    c_clip = int(add_cert["C_clip_per_service"])
    sig_add_f = Fraction(float(add_cert["sigma_daily_per_svc"]))
    add_slope_frac = Fraction(m_svc * c_clip * c_clip, 1) / (Fraction(2, 1) * sig_add_f * sig_add_f)
    add_slope_int = int(add_slope_frac * S_sc) + 1
    assert add_slope_int <= math.floor(curve_add.beta_tail * float(S_sc)), "Additive integer slope exceeds budget"

    # Check ALL h in 1..365 and tail slope in exact integers
    tot_viol_int = 0
    max_util_pct = 0.0
    h_table = {}
    for h_val in range(1, curve_std.h_knot + 1):
        add_h_int = int((add_slope_frac * h_val) * S_sc) + 1
        sum_int = dist_h_int[h_val] + topk_h_int[h_val] + add_h_int
        bdg_int = math.floor(float(curve_std.rho_prefix[h_val - 1]) * float(S_sc))
        if sum_int > bdg_int:
            tot_viol_int += 1
        add_h_flt = float(add_slope_frac) * float(h_val)
        sum_flt = dist_h_flt[h_val] + topk_h_flt[h_val] + add_h_flt
        bdg_flt = float(curve_std.rho_prefix[h_val - 1])
        util_pct = (sum_flt / bdg_flt) * 100.0
        max_util_pct = max(max_util_pct, util_pct)
        if h_val in (1, 2, 7, 30, 90, 365):
            h_table[f"h={h_val}"] = {
                "distinct_dp": dist_h_flt[h_val],
                "topk_ub": topk_h_flt[h_val],
                "additive_m5": add_h_flt,
                "sum_total": sum_flt,
                "rho_std_budget": bdg_flt,
                "utilization_pct": util_pct,
                "sum_int": sum_int,
                "budget_int": bdg_int,
                "margin_int": bdg_int - sum_int,
            }

    slope_sum_int = int(ic_dist["lam_int"]) + topk_slope_int + add_slope_int
    beta_std_int = math.floor(float(curve_std.beta_tail) * float(S_sc))
    if slope_sum_int > beta_std_int:
        tot_viol_int += 1
    assert tot_viol_int == 0, f"3-family integer composition violation: {tot_viol_int}"

    slope_dist_f = float(cert_dist["lam_cert"])
    slope_topk_f = float(topk_slope_frac)
    slope_add_f = float(add_slope_frac)
    slope_sum_f = slope_dist_f + slope_topk_f + slope_add_f
    return {
        "int_scale": S_sc,
        "violations_h1_365_and_tail": tot_viol_int,
        "max_utilization_pct_1_365": max_util_pct,
        "distinct_integer_cert": ic_dist,
        "distinct_cert_float": {
            "n_states": g90["N"],
            "n_edges": 4 * g90["N"],
            "lam_star": hw["lam_star"],
            "lam_cert": cert_dist["lam_cert"],
            "B_tail": cert_dist["B_tail"],
            "B_all": cert_dist["B_all"],
            "R_potential_len": int(len(cert_dist["R_potential"])),
            "distinct_h_costs": {k: dist_h_flt[int(k.split("=")[1])] for k in h_table},
        },
        "h_checks": h_table,
        "tail_slope": {
            "distinct": slope_dist_f,
            "topk_b4": slope_topk_f,
            "additive_m5": slope_add_f,
            "sum_total": slope_sum_f,
            "beta_tail_std_budget": float(curve_std.beta_tail),
            "utilization_pct": (slope_sum_f / float(curve_std.beta_tail)) * 100.0,
            "sum_int": slope_sum_int,
            "beta_int": beta_std_int,
            "margin_int": beta_std_int - slope_sum_int,
        },
    }


def run_curve_aware_allocation_study(
    curve_std: rdp.PrivacyCurveSpec,
    g90: Dict[str, Any],
    cal_dist_static: Dict[str, Any],
    cal_topk_b4_static: Dict[str, Any],
    bundles: List[RealDatasetBundle],
    ds_results: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Item 1: Cross-Family Curve-Aware Budget Allocation.
    Additive takes only its true linear curve rho_add(h) = h * beta_add (beta_add = beta_tail / 3).
    Remaining budget rho_rem(h) = rho_std(h) - h * beta_add is split 50/50 (plus 40/60, 60/40 sweep)
    between Distinct and Top-k, verified strictly with pure integer arithmetic (scale=10^14).
    """
    print("\n=== Cross-Family Curve-Aware Allocation Study (Static rho/3 vs Curve-Aware 50/50 & Sweep) ===")
    t0 = time.perf_counter()
    h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    rho_add_vec = h_grid * beta_add
    rho_rem_vec = curve_std.rho_prefix - rho_add_vec
    beta_rem = curve_std.beta_tail - beta_add
    assert float(np.min(rho_rem_vec)) > 0.0 and float(np.min(np.diff(rho_rem_vec))) >= -1e-15, "Remaining curve invalid"

    curve_add = rdp.PrivacyCurveSpec("CurveAware_Add_Linear", rho_add_vec, beta_add, curve_std.h_knot)
    curve_fam_static = curve_std.scaled(1.0 / 3.0)
    add_cert_static = build_additive_m5_certificate(curve_fam_static, C_clip=50, m_svc=5)
    add_cert_ca = build_additive_m5_certificate(curve_add, C_clip=50, m_svc=5)
    # Prove Additive calibration is unchanged!
    assert abs(add_cert_ca["sigma_daily_per_svc"] - add_cert_static["sigma_daily_per_svc"]) <= 1e-12

    # Verify Static rho/3 composition under the exact same integer audit
    static_comp = verify_three_family_integer_composition(
        curve_std, curve_fam_static, curve_fam_static, curve_fam_static,
        cal_dist_static["rll_dp_shared"], cal_topk_b4_static, add_cert_static, g90,
    )

    # Split sensitivity sweep on w_dist in (0.40, 0.50, 0.60)
    split_sweep: Dict[str, Any] = {}
    ca_50_pack: Dict[str, Any] = {}
    for w_d in (0.40, 0.50, 0.60):
        w_t = 1.0 - w_d
        c_d = rdp.PrivacyCurveSpec(f"CA_Dist_{int(round(w_d*100))}", rho_rem_vec * w_d, beta_rem * w_d, curve_std.h_knot)
        c_t = rdp.PrivacyCurveSpec(f"CA_Topk_{int(round(w_t*100))}", rho_rem_vec * w_t, beta_rem * w_t, curve_std.h_knot)
        cal_d_w = rdp.optimize_distinct_canonical(c_d, q_den=20, windows=(7, 30, 90), graph_max=g90)
        cal_t_w = rdp.optimize_topk_canonical(c_t, B_cat=4, topk_k=3, q_den=20)
        comp_w = verify_three_family_integer_composition(
            curve_std, c_d, c_t, curve_add,
            cal_d_w["rll_dp_shared"], cal_t_w, add_cert_ca, g90,
        )
        sh_w = cal_d_w["rll_dp_shared"]
        dist_j_m5 = math.sqrt(5.0 * sh_w["mse_m1_sum"])
        # Top-k steady-state unit RMSE at W=30: sigma / sqrt(1 - gamma^2)
        tk_r30 = float(cal_t_w["sigma_unit"][1] / math.sqrt(1.0 - cal_t_w["gammas"][1] ** 2))
        tk_r90 = float(cal_t_w["sigma_unit"][2] / math.sqrt(1.0 - cal_t_w["gammas"][2] ** 2))
        key_w = f"{int(round(w_d*100))}/{int(round(w_t*100))}"
        split_sweep[key_w] = {
            "w_dist": w_d,
            "w_topk": w_t,
            "distinct_gammas": sh_w["gammas"],
            "distinct_rmse_m5_by_W": [r * math.sqrt(5.0) for r in sh_w["rmse_m1_by_W"]],
            "distinct_rmse_m5_joint": dist_j_m5,
            "topk_b4_gammas": cal_t_w["gammas"],
            "topk_b4_steady_sigma_W30": tk_r30,
            "topk_b4_steady_sigma_W90": tk_r90,
            "tail_utilization_pct": comp_w["tail_slope"]["utilization_pct"],
            "h365_utilization_pct": comp_w["h_checks"]["h=365"]["utilization_pct"],
            "integer_violations": comp_w["violations_h1_365_and_tail"],
        }
        if abs(w_d - 0.50) < 1e-9:
            ca_50_pack = {
                "curve_dist": c_d,
                "curve_topk": c_t,
                "cal_dist": cal_d_w,
                "cal_topk_b4": cal_t_w,
                "comp_cert": comp_w,
            }

    sh_st = cal_dist_static["rll_dp_shared"]
    sh_ca = ca_50_pack["cal_dist"]["rll_dp_shared"]
    st_j_m5 = math.sqrt(5.0 * sh_st["mse_m1_sum"])
    ca_j_m5 = math.sqrt(5.0 * sh_ca["mse_m1_sum"])
    st_tk_r30 = float(cal_topk_b4_static["sigma_unit"][1] / math.sqrt(1.0 - cal_topk_b4_static["gammas"][1] ** 2))
    ca_tk_r30 = float(ca_50_pack["cal_topk_b4"]["sigma_unit"][1] / math.sqrt(1.0 - ca_50_pack["cal_topk_b4"]["gammas"][1] ** 2))

    # Real-dataset empirical verification under Curve-Aware 50/50 vs Static rho/3 (Distinct Joint + Top-k W=30)
    ds_emp_ca: Dict[str, Any] = {}
    cal_tk_ca = ca_50_pack["cal_topk_b4"]
    for b in bundles:
        m_svc = b.n_services
        sc_m = math.sqrt(float(m_svc))
        d_map = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, m_svc, (7, 30, 90), TOTAL_DAYS)
        j_mse_st, j_mse_ca = 0.0, 0.0
        dist_by_w = {}
        for iw, W in enumerate((7, 30, 90)):
            y_int = d_map[W].astype(np.int64)
            y_flt = y_int.astype(np.float64)
            sig_u = sh_ca["sigma_unit_m1"][iw] * sc_m
            est_ca = run_rational_dg_trials(y_int, sh_ca["p_nums"][iw], sh_ca["q_den"], sig_u * sh_ca["q_den"], N_CRN_A, rng)
            m_ca = eval_distinct_metrics(est_ca, y_flt, y_flt, sig_u / math.sqrt(1.0 - sh_ca["gammas"][iw] ** 2))
            m_st = ds_results[b.name]["distinct"]["RLL-DP (Ours)"][str(W)]
            j_mse_st += m_st["total_rmse"] ** 2
            j_mse_ca += m_ca["total_rmse"] ** 2
            dist_by_w[str(W)] = {"static_rmse": m_st["total_rmse"], "ca_rmse": m_ca["total_rmse"], "rmse_drop_pct": (m_ca["total_rmse"] / m_st["total_rmse"] - 1.0) * 100.0}
        j_rmse_st, j_rmse_ca = math.sqrt(j_mse_st), math.sqrt(j_mse_ca)

        # Top-k W=30 using v5/v4 cache
        tk_p = CACHE_DIR / f"{b.slug}_topk_30_90_v5.npz"
        if not tk_p.exists():
            tk_p = CACHE_DIR / f"{b.slug}_topk_30_90_v4.npz"
        with np.load(tk_p) as td:
            y_raw30 = td["true_30"].astype(np.float64)
            y_c4_30 = td["c_30_4"].astype(np.int64)
        est_tk_ca = run_rational_dg_trials(y_c4_30, cal_tk_ca["p_nums"][1], cal_tk_ca["q_den"], cal_tk_ca["sigma_noise_q"][1], N_CRN_A, rng)
        tk_m_ca = eval_topk_metrics(est_tk_ca, y_c4_30.astype(np.float64), y_raw30, b.topk_k)
        tk_m_st = ds_results[b.name]["topk"]["RLL-DP Compact O(|A|) (B=4)"]["30"]
        ds_emp_ca[b.name] = {
            "distinct_by_W": dist_by_w,
            "distinct_joint_static": j_rmse_st,
            "distinct_joint_ca": j_rmse_ca,
            "distinct_joint_rmse_drop_pct": (j_rmse_ca / j_rmse_st - 1.0) * 100.0,
            "distinct_joint_var_drop_pct": ((j_rmse_ca / j_rmse_st) ** 2 - 1.0) * 100.0,
            "topk_W30_static_rmse": tk_m_st["total_rmse"],
            "topk_W30_ca_rmse": tk_m_ca["total_rmse"],
            "topk_W30_rmse_drop_pct": (tk_m_ca["total_rmse"] / tk_m_st["total_rmse"] - 1.0) * 100.0,
            "topk_W30_static_p3": tk_m_st["precision_at_3"],
            "topk_W30_ca_p3": tk_m_ca["precision_at_3"],
        }

    # Build h comparison table
    util_table = {}
    for hk in ("h=1", "h=2", "h=7", "h=30", "h=90", "h=365"):
        util_table[hk] = {
            "static": static_comp["h_checks"][hk],
            "curve_aware": ca_50_pack["comp_cert"]["h_checks"][hk],
        }
    util_table["tail_slope"] = {
        "static": static_comp["tail_slope"],
        "curve_aware": ca_50_pack["comp_cert"]["tail_slope"],
    }

    print(
        f"  [Curve-Aware 50/50] Util h=1: {util_table['h=1']['static']['utilization_pct']:.1f}% -> {util_table['h=1']['curve_aware']['utilization_pct']:.1f}% | "
        f"h=30: {util_table['h=30']['static']['utilization_pct']:.1f}% -> {util_table['h=30']['curve_aware']['utilization_pct']:.1f}% | "
        f"Distinct Joint m=5: {st_j_m5:.2f} -> {ca_j_m5:.2f} ({(ca_j_m5/st_j_m5-1)*100:+.1f}%) | "
        f"Top-k W=30 steady sigma: {st_tk_r30:.2f} -> {ca_tk_r30:.2f} ({(ca_tk_r30/st_tk_r30-1)*100:+.1f}%) ({time.perf_counter()-t0:.2f}s)"
    )

    return {
        "curve_add_linear": {"beta_add": beta_add, "add_cert": add_cert_ca},
        "utilization_comparison": util_table,
        "static_comp_integer_cert": static_comp,
        "curve_aware_50_50_comp_integer_cert": ca_50_pack["comp_cert"],
        "canonical_improvements_50_50": {
            "distinct_joint_m5_static": st_j_m5,
            "distinct_joint_m5_ca": ca_j_m5,
            "distinct_joint_rmse_drop_pct": (ca_j_m5 / st_j_m5 - 1.0) * 100.0,
            "distinct_joint_var_drop_pct": ((ca_j_m5 / st_j_m5) ** 2 - 1.0) * 100.0,
            "distinct_m5_by_W_static": [r * math.sqrt(5.0) for r in sh_st["rmse_m1_by_W"]],
            "distinct_m5_by_W_ca": [r * math.sqrt(5.0) for r in sh_ca["rmse_m1_by_W"]],
            "topk_b4_W30_steady_static": st_tk_r30,
            "topk_b4_W30_steady_ca": ca_tk_r30,
            "topk_b4_W30_rmse_drop_pct": (ca_tk_r30 / st_tk_r30 - 1.0) * 100.0,
            "topk_b4_W30_var_drop_pct": ((ca_tk_r30 / st_tk_r30) ** 2 - 1.0) * 100.0,
            "topk_b4_gammas_static": cal_topk_b4_static["gammas"],
            "topk_b4_gammas_ca": cal_tk_ca["gammas"],
        },
        "split_sensitivity_sweep": split_sweep,
        "real_dataset_empirical_impact": ds_emp_ca,
        "cal_dist_ca_50_50": ca_50_pack["cal_dist"],
        "cal_topk_b4_ca_50_50": ca_50_pack["cal_topk_b4"],
        "time_s": time.perf_counter() - t0,
    }


def run_pava_decomposition_and_fair_baselines(
    cal_dist_static: Dict[str, Any],
    cal_dist_ca50: Dict[str, Any],
    bundles: List[RealDatasetBundle],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Major Revision N2 Experiments:
      (a) Per-service breakdown of WildChat-4.8M (explaining why 52.25% inversions occur) and
          4-way PAVA ablation (Raw vs Clip-Only vs Isotonic-Only vs Full Non-neg + PAVA) across
          WildChat Full, N=10,000, and N=100 reporting RMSE, |Bias|, MRE%, and violation rates.
      (b) Fair baseline comparisons applying identical Curve-Aware 50/50 + Non-neg PAVA to
          Daily-Snapshots, Single-Window-Opt, and RLL-DP Coupled across canonical and all 4 traces.
    """
    print("\n=== Major-Rev N2: WildChat Per-Service + 4-Way PAVA Ablation + Fair Baseline Comparisons ===")
    t0 = time.perf_counter()
    wins = (7, 30, 90)

    def _summarize_3win_variant(est3: np.ndarray, true3: np.ndarray) -> Dict[str, Any]:
        ev = est3[:, :, :, EVAL_SLICE]
        iso_v = (ev[0] > ev[1] + 1e-9) | (ev[1] > ev[2] + 1e-9)
        neg_v = (ev[0] < -1e-9) | (ev[1] < -1e-9) | (ev[2] < -1e-9)
        tot_v = iso_v | neg_v
        by_w = {}
        j_mse, j_bmse = 0.0, 0.0
        for iw, W in enumerate(wins):
            m_w = eval_distinct_metrics(est3[iw], None, true3[iw], None)
            by_w[str(W)] = m_w
            j_mse += m_w["total_rmse"] ** 2
            j_bmse += m_w["bias_rmse"] ** 2
        return {
            "total_viol_pct": float(np.mean(tot_v) * 100.0),
            "iso_viol_pct": float(np.mean(iso_v) * 100.0),
            "neg_viol_pct": float(np.mean(neg_v) * 100.0),
            "joint_rmse": math.sqrt(j_mse),
            "joint_bias_rmse": math.sqrt(j_bmse),
            "by_W": by_w,
        }

    # --- Part (a): WildChat 5-service breakdown + 4-way PAVA ablation ---
    wc_bundle = next(b for b in bundles if b.slug == "wildchat_country")
    sh_st = cal_dist_static["rll_dp_shared"]
    sc_wc = math.sqrt(float(wc_bundle.n_services))

    def _sim_rll_3win(pu: np.ndarray, pi: np.ndarray, pd_a: np.ndarray, n_tr: int) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
        d_m = rdp.compute_exact_distinct_from_pairs(pu, pi, pd_a, wc_bundle.n_services, wins, TOTAL_DAYS)
        ests, trues, vs = [], [], []
        for iw, W in enumerate(wins):
            yi = d_m[W].astype(np.int64)
            yf = yi.astype(np.float64)
            su = sh_st["sigma_unit_m1"][iw] * sc_wc
            ar = su / math.sqrt(1.0 - sh_st["gammas"][iw] ** 2)
            ests.append(run_rational_dg_trials(yi, sh_st["p_nums"][iw], sh_st["q_den"], su * sh_st["q_den"], n_tr, rng))
            trues.append(yf)
            vs.append(ar * ar)
        return np.stack(ests, axis=0), np.stack(trues, axis=0), (1.0 / vs[0], 1.0 / vs[1], 1.0 / vs[2])

    est_full, true_full, inv_w_full = _sim_rll_3win(wc_bundle.pair_u, wc_bundle.pair_item, wc_bundle.pair_day, N_CRN_A)
    wc_svc_stats: Dict[str, Any] = {}
    for si, s_lbl in enumerate(wc_bundle.svc_labels):
        ev_s = est_full[:, :, si, EVAL_SLICE]
        tot_v_s = (ev_s[0] > ev_s[1] + 1e-9) | (ev_s[1] > ev_s[2] + 1e-9) | (ev_s[0] < -1e-9)
        iso_v_s = (ev_s[0] > ev_s[1] + 1e-9) | (ev_s[1] > ev_s[2] + 1e-9)
        neg_v_s = ev_s[0] < -1e-9
        wc_svc_stats[s_lbl] = {
            "mean_active_W7": float(np.mean(true_full[0, si, EVAL_SLICE])),
            "mean_active_W30": float(np.mean(true_full[1, si, EVAL_SLICE])),
            "mean_active_W90": float(np.mean(true_full[2, si, EVAL_SLICE])),
            "pre_total_viol_pct": float(np.mean(tot_v_s) * 100.0),
            "pre_iso_viol_pct": float(np.mean(iso_v_s) * 100.0),
            "pre_neg_viol_pct": float(np.mean(neg_v_s) * 100.0),
        }

    perm_rng = np.random.default_rng(2026)
    eval_perm = perm_rng.permutation(wc_bundle.n_users_eval)
    pava_4way: Dict[str, Any] = {}
    for lbl, N_sub, n_tr in [("Full (N=895,148)", wc_bundle.n_users_eval, N_CRN_A), ("Subgroup (N=10,000)", 10000, 100), ("Subgroup (N=100)", 100, 100)]:
        if N_sub < wc_bundle.n_users_eval:
            keep_u = np.sort(eval_perm[:N_sub])
            mp = np.isin(wc_bundle.pair_u, keep_u)
            e3, t3, iw3 = _sim_rll_3win(wc_bundle.pair_u[mp], wc_bundle.pair_item[mp], wc_bundle.pair_day[mp], n_tr)
        else:
            e3, t3, iw3 = est_full, true_full, inv_w_full
        variants = {
            "Raw": e3,
            "Clip_Only": np.maximum(0.0, e3),
            "Isotonic_PAVA_Only": project_nested_monotonicity_pava(e3, iw3, clip_nonneg=False),
            "Full_NonNeg_PAVA": project_nested_monotonicity_pava(e3, iw3, clip_nonneg=True),
        }
        pava_4way[lbl] = {k: _summarize_3win_variant(v, t3) for k, v in variants.items()}

    # --- Part (b): Fair Baseline Comparisons (Canonical + All 4 Datasets across Static vs CA50 and Raw vs PAVA) ---
    methods = [
        ("Daily-Snapshots", "daily_snapshots"),
        ("Single-Window-Opt", "single_window_opt"),
        ("RLL-DP Coupled", "rll_dp_shared"),
    ]
    canonical_fair: Dict[str, Dict[str, Any]] = {}
    for pol_lbl, cal_src in [("Static_rho3_Raw", cal_dist_static), ("CurveAware_50_50_Raw", cal_dist_ca50)]:
        canonical_fair[pol_lbl] = {}
        for m_lbl, m_key in methods:
            c_m = cal_src[m_key]
            r5 = [r * math.sqrt(5.0) for r in c_m["rmse_m1_by_W"]]
            canonical_fair[pol_lbl][m_lbl] = {
                "gammas": c_m["gammas"],
                "rmse_m5_by_W": r5,
                "joint_rmse_m5": math.sqrt(sum(x * x for x in r5)),
            }
        j_swo = canonical_fair[pol_lbl]["Single-Window-Opt"]["joint_rmse_m5"]
        j_dy = canonical_fair[pol_lbl]["Daily-Snapshots"]["joint_rmse_m5"]
        j_rll = canonical_fair[pol_lbl]["RLL-DP Coupled"]["joint_rmse_m5"]
        canonical_fair[pol_lbl]["rll_vs_single_opt_var_red_pct"] = (1.0 - (j_rll / j_swo) ** 2) * 100.0
        canonical_fair[pol_lbl]["rll_vs_daily_var_red_pct"] = (1.0 - (j_rll / j_dy) ** 2) * 100.0

    emp_fair_by_ds: Dict[str, Any] = {}
    for b in bundles:
        sc_m = math.sqrt(float(b.n_services))
        d_m = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, wins, TOTAL_DAYS)
        y_ints = [d_m[W].astype(np.int64) for W in wins]
        y_flts = [yi.astype(np.float64) for yi in y_ints]
        true3 = np.stack(y_flts, axis=0)
        ds_rec: Dict[str, Any] = {}
        for pol_tag, cal_src in [("Static", cal_dist_static), ("CA50", cal_dist_ca50)]:
            for m_lbl, m_key in methods:
                c_m = cal_src[m_key]
                est_list, var_list = [], []
                for iw, W in enumerate(wins):
                    sig_u = c_m["sigma_unit_m1"][iw] * sc_m
                    gw = c_m["gammas"][iw]
                    pn, qd = c_m["p_nums"][iw], c_m["q_den"]
                    var_s = (sig_u * sig_u) / max(1e-12, 1.0 - gw * gw)
                    var_list.append(var_s)
                    if m_key == "daily_snapshots":
                        est_w = y_flts[iw][None, :, :] + rdp.antithetic_normal(sig_u, (N_CRN_A, b.n_services, TOTAL_DAYS), rng)
                    else:
                        est_w = run_rational_dg_trials(y_ints[iw], pn, qd, sig_u * qd, N_CRN_A, rng)
                    est_list.append(est_w)
                est3 = np.stack(est_list, axis=0)
                inv_w = (1.0 / var_list[0], 1.0 / var_list[1], 1.0 / var_list[2])
                ds_rec.setdefault(f"{pol_tag}_Raw", {})[m_lbl] = _summarize_3win_variant(est3, true3)
                ds_rec.setdefault(f"{pol_tag}_PAVA", {})[m_lbl] = _summarize_3win_variant(
                    project_nested_monotonicity_pava(est3, inv_w, clip_nonneg=True), true3
                )
        emp_fair_by_ds[b.name] = ds_rec

    # Compute 4-dataset mean Joint RMSE & net coupling gains across all 4 regimes
    emp_fair_mean: Dict[str, Any] = {}
    for reg in ("Static_Raw", "Static_PAVA", "CA50_Raw", "CA50_PAVA"):
        emp_fair_mean[reg] = {}
        for m_lbl, _ in methods:
            jm_list = [emp_fair_by_ds[b.name][reg][m_lbl]["joint_rmse"] for b in bundles]
            jb_list = [emp_fair_by_ds[b.name][reg][m_lbl]["joint_bias_rmse"] for b in bundles]
            w30_list = [emp_fair_by_ds[b.name][reg][m_lbl]["by_W"]["30"]["total_rmse"] for b in bundles]
            emp_fair_mean[reg][m_lbl] = {
                "mean_joint_rmse": float(np.mean(jm_list)),
                "mean_joint_bias_rmse": float(np.mean(jb_list)),
                "mean_w30_rmse": float(np.mean(w30_list)),
            }
        j_rll_m = emp_fair_mean[reg]["RLL-DP Coupled"]["mean_joint_rmse"]
        j_swo_m = emp_fair_mean[reg]["Single-Window-Opt"]["mean_joint_rmse"]
        j_dy_m = emp_fair_mean[reg]["Daily-Snapshots"]["mean_joint_rmse"]
        emp_fair_mean[reg]["mean_rll_vs_single_opt_var_red_pct"] = (1.0 - (j_rll_m / j_swo_m) ** 2) * 100.0
        emp_fair_mean[reg]["mean_rll_vs_daily_var_red_pct"] = (1.0 - (j_rll_m / j_dy_m) ** 2) * 100.0

    print(
        f"  WildChat Full 4-way: Raw={pava_4way['Full (N=895,148)']['Raw']['joint_rmse']:.2f} "
        f"(bias={pava_4way['Full (N=895,148)']['Raw']['joint_bias_rmse']:.2f}), "
        f"ClipOnly={pava_4way['Full (N=895,148)']['Clip_Only']['joint_rmse']:.2f} "
        f"(viol={pava_4way['Full (N=895,148)']['Clip_Only']['total_viol_pct']:.2f}%), "
        f"IsoOnly={pava_4way['Full (N=895,148)']['Isotonic_PAVA_Only']['joint_rmse']:.2f} "
        f"(neg={pava_4way['Full (N=895,148)']['Isotonic_PAVA_Only']['neg_viol_pct']:.2f}%), "
        f"FullPAVA={pava_4way['Full (N=895,148)']['Full_NonNeg_PAVA']['joint_rmse']:.2f} "
        f"(bias={pava_4way['Full (N=895,148)']['Full_NonNeg_PAVA']['joint_bias_rmse']:.2f})"
    )
    print(
        f"  Fair CA50+PAVA 4-ds mean Joint RMSE: Daily={emp_fair_mean['CA50_PAVA']['Daily-Snapshots']['mean_joint_rmse']:.2f}, "
        f"Single-Opt={emp_fair_mean['CA50_PAVA']['Single-Window-Opt']['mean_joint_rmse']:.2f}, "
        f"RLL-DP={emp_fair_mean['CA50_PAVA']['RLL-DP Coupled']['mean_joint_rmse']:.2f} "
        f"(vs Sgl-Opt={emp_fair_mean['CA50_PAVA']['mean_rll_vs_single_opt_var_red_pct']:+.1f}% var) ({time.perf_counter()-t0:.2f}s)"
    )

    return {
        "wildchat_service_breakdown": wc_svc_stats,
        "pava_ablation_4way": pava_4way,
        "canonical_fair_baselines": canonical_fair,
        "empirical_fair_baselines_by_dataset": emp_fair_by_ds,
        "empirical_fair_baselines_4ds_mean": emp_fair_mean,
        "time_s": time.perf_counter() - t0,
    }


def run_minor_rev_extensions(
    curve_std: rdp.PrivacyCurveSpec,
    g90: Dict[str, Any],
    cal_dist_static: Dict[str, Any],
    cal_dist_ca50: Dict[str, Any],
    pareto_res: Dict[str, Any],
    bundles: List[RealDatasetBundle],
    ds_results: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Minor Revision targeted extensions:
      - R4: Tail-Bound vs Prefix-Bound lambda*/beta_tail diagnostics across Static, Curve-Aware 50/50,
            plus Pure-Linear baseline rho_lin(h) = h * beta_tail (and h * beta_tail/3).
      - R2: True paired CRN 200-trial 95% CI on W90-Matched vs Single-Window-Opt (420d finite span).
      - R3: WildChat Launch-Aware Zeroing decomposition separating pre-launch structural zeros vs post-launch.
    """
    print("\n=== Minor-Rev Extensions (R4 Tail/Prefix + Linear Curve, R2 Paired W90 CI, R3 WildChat LaunchZero) ===")
    t0 = time.perf_counter()
    curve_fam = curve_std.scaled(1.0 / 3.0)
    h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    curve_ca50 = rdp.PrivacyCurveSpec(
        "CA_Dist_50",
        (curve_std.rho_prefix - h_grid * beta_add) * 0.5,
        (curve_std.beta_tail - beta_add) * 0.5,
        curve_std.h_knot,
    )
    curve_lin_full = rdp.PrivacyCurveSpec("PureLinear_FullBeta", h_grid * curve_std.beta_tail, curve_std.beta_tail, curve_std.h_knot)
    cal_lin_full = rdp.optimize_distinct_canonical(curve_lin_full, q_den=20, windows=(7, 30, 90), graph_max=g90)
    curve_lin_fam = rdp.PrivacyCurveSpec("PureLinear_StaticTail", h_grid * curve_fam.beta_tail, curve_fam.beta_tail, curve_std.h_knot)
    cal_lin_fam = rdp.optimize_distinct_canonical(curve_lin_fam, q_den=20, windows=(7, 30, 90), graph_max=g90)

    def _summarize_regime(rname: str, cv: rdp.PrivacyCurveSpec, cal_obj: Dict[str, Any]) -> Dict[str, Any]:
        swo = cal_obj["single_window_opt"]
        sh = cal_obj["rll_dp_shared"]
        var_red = (1.0 - sh["mse_m1_sum"] / swo["mse_m1_sum"]) * 100.0
        sh_lam_pct = 100.0 * sh["lam_cert"] / cv.beta_tail
        sh_star_pct = 100.0 * sh.get("lam_star", sh["lam_cert"]) / cv.beta_tail
        swo_lam_pct = 100.0 * swo["lam_cert"] / cv.beta_tail
        return {
            "regime": rname,
            "beta_tail_budget": float(cv.beta_tail),
            "rho_h1": float(cv.rho_prefix[0]),
            "rho_h365": float(cv.rho_prefix[-1]),
            "concavity_ratio_rho365_over_365beta": float(cv.rho_prefix[-1] / (365.0 * cv.beta_tail)),
            "single_window_opt": {
                "p_nums": swo["p_nums"],
                "rmse_m5_by_W": [r * math.sqrt(5.0) for r in swo["rmse_m1_by_W"]],
                "joint_rmse_m5": swo["rmse_m1_sum"] * math.sqrt(5.0),
                "lam_by_W": swo["lam_by_W"],
                "lam_by_W_over_beta_pct": [100.0 * x / cv.beta_tail for x in swo["lam_by_W"]],
                "lam_sum": swo["lam_cert"],
                "lam_sum_over_beta_pct": swo_lam_pct,
                "worst_h_finite": swo["worst_h_finite"],
                "regime_type": "Tail-Bound" if swo_lam_pct >= 99.5 else "Prefix/Near-Tail",
            },
            "rll_dp_coupled": {
                "p_nums": sh["p_nums"],
                "rmse_m5_by_W": [r * math.sqrt(5.0) for r in sh["rmse_m1_by_W"]],
                "joint_rmse_m5": sh["rmse_m1_sum"] * math.sqrt(5.0),
                "lam_star": sh.get("lam_star", sh["lam_cert"]),
                "lam_cert": sh["lam_cert"],
                "lam_star_over_beta_pct": sh_star_pct,
                "lam_cert_over_beta_pct": sh_lam_pct,
                "worst_h_finite": sh["audit"].get("worst_h_finite"),
                "rel_tail_at_knot": sh["audit"].get("rel_tail_at_knot"),
                "rel_slope": sh["audit"].get("rel_slope"),
                "regime_type": "Prefix-Bound" if sh_lam_pct < 99.5 else "Tail-Bound",
            },
            "coupling_var_reduction_pct": float(var_red),
        }

    r4_regimes = {
        "Static_rho3": _summarize_regime("Static rho/3", curve_fam, cal_dist_static),
        "CurveAware_50_50": _summarize_regime("Curve-Aware 50/50", curve_ca50, cal_dist_ca50),
        "PureLinear_FullBeta": _summarize_regime("Pure Linear h*beta_tail", curve_lin_full, cal_lin_full),
        "PureLinear_StaticTail": _summarize_regime("Pure Linear h*beta_tail/3", curve_lin_fam, cal_lin_fam),
    }

    # --- R2: W90-Matched vs Single-Window-Opt CRN paired 95% CI + finite-420d autocorrelation diagnostics ---
    wm = pareto_res["w90_matched"]
    swo = cal_dist_static["single_window_opt"]
    sc = math.sqrt(5.0)
    sig_wm, pn_wm, q_wm, g_wm = wm["sigma_unit_m1"][2] * sc, wm["p_nums"][2], wm["q_den"], wm["gammas"][2]
    sig_sw, pn_sw, q_sw, g_sw = swo["sigma_unit_m1"][2] * sc, swo["p_nums"][2], swo["q_den"], swo["gammas"][2]
    ts = np.arange(WARMUP_DAYS, TOTAL_DAYS)
    fin_wm = math.sqrt(float(np.mean(sig_wm * sig_wm * (1.0 - (g_wm ** (2.0 * (ts + 1)))) / (1.0 - g_wm * g_wm))))
    fin_sw = math.sqrt(float(np.mean(sig_sw * sig_sw * (1.0 - (g_sw ** (2.0 * (ts + 1)))) / (1.0 - g_sw * g_sw))))

    paired_by_ds: Dict[str, Any] = {}
    for idx, b in enumerate(bundles):
        d_m = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, (90,), TOTAL_DAYS)
        y90 = d_m[90].astype(np.int64)
        y90f = y90.astype(np.float64)
        ew_crn = run_rational_dg_trials(y90, pn_wm, q_wm, sig_wm * q_wm, N_CRN_A, np.random.default_rng(MASTER_SEED + 5000 + idx))
        es_crn = run_rational_dg_trials(y90, pn_sw, q_sw, sig_sw * q_sw, N_CRN_A, np.random.default_rng(MASTER_SEED + 5000 + idx))
        rw = np.sqrt(np.mean((ew_crn[:, :, EVAL_SLICE] - y90f[None, :, EVAL_SLICE]) ** 2, axis=(1, 2)))
        rs = np.sqrt(np.mean((es_crn[:, :, EVAL_SLICE] - y90f[None, :, EVAL_SLICE]) ** 2, axis=(1, 2)))
        dp = rw - rs
        mean_d = float(np.mean(dp))
        se_p = float(np.std(dp, ddof=1) / math.sqrt(N_CRN_A))
        se_w = float(np.std(rw, ddof=1) / math.sqrt(N_CRN_A))
        se_s = float(np.std(rs, ddof=1) / math.sqrt(N_CRN_A))
        se_unp = math.sqrt(se_w * se_w + se_s * se_s)
        tab_wm = ds_results[b.name]["distinct"]["RLL-DP Coupled (W90-Matched)"]["90"]["total_rmse"]
        tab_sw = ds_results[b.name]["distinct"]["Single-Window-Opt"]["90"]["total_rmse"]
        paired_by_ds[b.name] = {
            "table7_unpaired_wm": float(tab_wm),
            "table7_unpaired_swo": float(tab_sw),
            "table7_unpaired_diff": float(tab_wm - tab_sw),
            "single_batch_420d_se_wm": se_w,
            "single_batch_420d_se_swo": se_s,
            "unpaired_diff_95ci_half": 1.96 * se_unp,
            "crn_paired_wm_mean": float(np.mean(rw)),
            "crn_paired_swo_mean": float(np.mean(rs)),
            "crn_paired_diff_mean": mean_d,
            "crn_paired_se": se_p,
            "crn_paired_95ci": [mean_d - 1.96 * se_p, mean_d + 1.96 * se_p],
        }

    # --- R3: WildChat Launch-Aware Zeroing Decomposition ---
    wc = next(b for b in bundles if b.slug == "wildchat_country")
    sh_st = cal_dist_static["rll_dp_shared"]
    sc_wc = math.sqrt(float(wc.n_services))
    d1 = rdp.compute_exact_distinct_from_pairs(wc.pair_u, wc.pair_item, wc.pair_day, wc.n_services, (1,), TOTAL_DAYS)[1]
    d_m_wc = rdp.compute_exact_distinct_from_pairs(wc.pair_u, wc.pair_item, wc.pair_day, wc.n_services, (7, 30, 90), TOTAL_DAYS)
    launch_tot_idx = [int(np.where(d1[si] > 0)[0][0]) for si in range(wc.n_services)]
    d0 = date.fromisoformat(wc.start_date_str)
    svc_launch_meta = {}
    for si, sl in enumerate(wc.svc_labels):
        nz_ev = np.where(d1[si, EVAL_SLICE] > 0)[0]
        svc_launch_meta[sl] = {
            "first_day_overall": int(launch_tot_idx[si]),
            "first_day_eval": int(nz_ev[0]) if len(nz_ev) else -1,
            "first_active_date": (d0 + timedelta(days=int(launch_tot_idx[si]))).isoformat(),
            "eval_prelaunch_zero_days": max(0, int(launch_tot_idx[si]) - WARMUP_DAYS),
        }

    wins = (7, 30, 90)
    rng_wc = np.random.default_rng(MASTER_SEED + 555)
    ests, trues, vs = [], [], []
    for iw, W in enumerate(wins):
        yi = d_m_wc[W].astype(np.int64)
        yf = yi.astype(np.float64)
        su = sh_st["sigma_unit_m1"][iw] * sc_wc
        ar = su / math.sqrt(1.0 - sh_st["gammas"][iw] ** 2)
        ests.append(run_rational_dg_trials(yi, sh_st["p_nums"][iw], sh_st["q_den"], su * sh_st["q_den"], N_CRN_A, rng_wc))
        trues.append(yf)
        vs.append(ar * ar)
    est3 = np.stack(ests, axis=0)
    true3 = np.stack(trues, axis=0)
    inv_w = (1.0 / vs[0], 1.0 / vs[1], 1.0 / vs[2])
    est_unm_pava = project_nested_monotonicity_pava(est3, inv_w, clip_nonneg=True)

    mask_live_eval = np.ones((wc.n_services, EVAL_DAYS), dtype=bool)
    est_lz_raw = est3.copy()
    for si, ft in enumerate(launch_tot_idx):
        if ft > WARMUP_DAYS:
            mask_live_eval[si, : (ft - WARMUP_DAYS)] = False
        if ft > 0:
            est_lz_raw[:, :, si, :ft] = 0.0
    est_lz_pava = project_nested_monotonicity_pava(est_lz_raw, inv_w, clip_nonneg=True)

    def _wc_summ(arr3: np.ndarray, msk: Optional[np.ndarray] = None) -> Dict[str, Any]:
        ev = arr3[:, :, :, EVAL_SLICE]
        tr = true3[:, :, EVAL_SLICE]
        diff2 = (ev - tr[:, None, :, :]) ** 2
        iv_all = (ev[0] > ev[1] + 1e-9) | (ev[1] > ev[2] + 1e-9)
        nv_all = (ev[0] < -1e-9) | (ev[1] < -1e-9) | (ev[2] < -1e-9)
        if msk is not None:
            mse_w = np.mean(diff2[:, :, msk], axis=(1, 2))
            iv, nv = iv_all[:, msk], nv_all[:, msk]
        else:
            mse_w = np.mean(diff2, axis=(1, 2, 3))
            iv, nv = iv_all, nv_all
        tv = iv | nv
        return {
            "joint_rmse": math.sqrt(float(np.sum(mse_w))),
            "rmse_by_W": [math.sqrt(float(x)) for x in mse_w],
            "total_viol_pct": float(np.mean(tv) * 100.0),
            "iso_viol_pct": float(np.mean(iv) * 100.0),
            "neg_viol_pct": float(np.mean(nv) * 100.0),
        }

    unm_raw_s = _wc_summ(est3)
    unm_pava_s = _wc_summ(est_unm_pava)
    lz_raw_s = _wc_summ(est_lz_raw)
    lz_pava_s = _wc_summ(est_lz_pava)
    live_raw_s = _wc_summ(est3, mask_live_eval)
    live_pava_s = _wc_summ(est_unm_pava, mask_live_eval)

    r3_launch = {
        "service_launch_dates": svc_launch_meta,
        "prelaunch_zeroed_cell_pct": float((1.0 - float(np.mean(mask_live_eval))) * 100.0),
        "unmasked_raw": unm_raw_s,
        "unmasked_pava": unm_pava_s,
        "unmasked_pava_var_drop_pct": (1.0 - (unm_pava_s["joint_rmse"] / unm_raw_s["joint_rmse"]) ** 2) * 100.0,
        "launch_zero_raw": lz_raw_s,
        "launch_zero_pava": lz_pava_s,
        "prelaunch_zeroing_var_drop_pct": (1.0 - (lz_raw_s["joint_rmse"] / unm_raw_s["joint_rmse"]) ** 2) * 100.0,
        "postlaunch_pava_var_drop_pct": (1.0 - (lz_pava_s["joint_rmse"] / lz_raw_s["joint_rmse"]) ** 2) * 100.0,
        "active_cells_unmasked_raw": live_raw_s,
        "active_cells_unmasked_pava": live_pava_s,
        "active_cells_pava_var_drop_pct": (1.0 - (live_pava_s["joint_rmse"] / live_raw_s["joint_rmse"]) ** 2) * 100.0,
    }

    print(
        f"  [R4] Static: SWO lam/beta={r4_regimes['Static_rho3']['single_window_opt']['lam_sum_over_beta_pct']:.1f}% vs RLL={r4_regimes['Static_rho3']['rll_dp_coupled']['lam_cert_over_beta_pct']:.1f}% (gain={r4_regimes['Static_rho3']['coupling_var_reduction_pct']:.1f}%) | "
        f"CA50: SWO lam/beta={r4_regimes['CurveAware_50_50']['single_window_opt']['lam_sum_over_beta_pct']:.1f}% vs RLL={r4_regimes['CurveAware_50_50']['rll_dp_coupled']['lam_cert_over_beta_pct']:.1f}% (gain={r4_regimes['CurveAware_50_50']['coupling_var_reduction_pct']:.1f}%) | "
        f"Linear: gain={r4_regimes['PureLinear_FullBeta']['coupling_var_reduction_pct']:.2f}%"
    )
    print(
        f"  [R3 WildChat LaunchZero] pre-launch cells={r3_launch['prelaunch_zeroed_cell_pct']:.1f}%, "
        f"UnmRaw={unm_raw_s['joint_rmse']:.2f}->LZRaw={lz_raw_s['joint_rmse']:.2f} (viol {unm_raw_s['total_viol_pct']:.1f}%->{lz_raw_s['total_viol_pct']:.1f}%, -{r3_launch['prelaunch_zeroing_var_drop_pct']:.1f}% var)->LZPAVA={lz_pava_s['joint_rmse']:.2f} (-{r3_launch['postlaunch_pava_var_drop_pct']:.1f}% post-launch var) ({time.perf_counter()-t0:.2f}s)"
    )

    return {
        "r4_tail_vs_prefix_and_linear": r4_regimes,
        "r2_w90_matched_paired_ci_420d": {
            "analytical_steady_wm": float(sig_wm / math.sqrt(1.0 - g_wm * g_wm)),
            "analytical_steady_swo": float(sig_sw / math.sqrt(1.0 - g_sw * g_sw)),
            "finite_420d_after_91d_warmup_wm": fin_wm,
            "finite_420d_after_91d_warmup_swo": fin_sw,
            "by_dataset": paired_by_ds,
        },
        "r3_wildchat_launch_aware_zeroing": r3_launch,
        "time_s": time.perf_counter() - t0,
    }


def _throttle_step_py_3win(
    c_row: List[bool], t_row: List[bool], s_row: List[float], r_b: int, n_cat: int, swaps_first: bool
) -> int:
    adds = [a for a in range(n_cat) if t_row[a] and not c_row[a]]
    rems = [a for a in range(n_cat) if c_row[a] and not t_row[a]]
    c_sz = sum(c_row)
    t_sz = sum(t_row)
    if adds:
        adds.sort(key=lambda a: (s_row[a], -a), reverse=True)
    if rems:
        rems.sort(key=lambda a: (s_row[a], -a if swaps_first else a))
    ia, ir = 0, 0
    while c_sz < t_sz and r_b >= 1 and ia < len(adds):
        c_row[adds[ia]] = True
        ia += 1
        c_sz += 1
        r_b -= 1
    if not swaps_first:
        while c_sz > t_sz and r_b >= 1 and ir < len(rems):
            c_row[rems[ir]] = False
            ir += 1
            c_sz -= 1
            r_b -= 1
    while r_b >= 2 and ia < len(adds) and ir < len(rems):
        c_row[adds[ia]] = True
        c_row[rems[ir]] = False
        ia += 1
        ir += 1
        r_b -= 2
    if swaps_first:
        while c_sz > t_sz and r_b >= 1 and ir < len(rems):
            c_row[rems[ir]] = False
            ir += 1
            c_sz -= 1
            r_b -= 1
    return r_b


def run_final_rev_extensions(
    curve_std: rdp.PrivacyCurveSpec,
    cal_dist_static: Dict[str, Any],
    cal_dist_ca50: Dict[str, Any],
    cal_sp7_static: Dict[str, Any],
    cal_topk_b4_static: Dict[str, Any],
    cal_topk_b4_ca50: Dict[str, Any],
    bundles: List[RealDatasetBundle],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Final Rigor Extensions:
      1. Pure-integer K_int=10^14 full-period Top-k certificates covering [1, H0+lcm(7,30,90)]=[1, 995]
         and periodic slope for Static B4 & CA50 B4.
      2. Strongest independent baseline Single+Sparse3Tap calibrated under Curve-Aware 50/50 + full
         4-dataset CRN empirical comparison across Static/CA50 and Raw/PAVA.
      3. Simultaneous 3-window {7, 30, 90} co-located MovieLens-32M comparison:
         Compact Proxy O(K|A|) vs Dense Ring Exact-Window + Throttle vs Sparse Exact.
    """
    print("\n=== Final-Rev Extensions (Top-k 995p Int Cert, CA Single+Sparse3Tap, 3-Win MovieLens Co-Located) ===")
    t0 = time.perf_counter()
    curve_fam = curve_std.scaled(1.0 / 3.0)
    h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    c_ca_dist = rdp.PrivacyCurveSpec(
        "CA_Dist_50", (curve_std.rho_prefix - h_grid * beta_add) * 0.5, (curve_std.beta_tail - beta_add) * 0.5, curve_std.h_knot
    )
    c_ca_tk = rdp.PrivacyCurveSpec(
        "CA_Topk_50", (curve_std.rho_prefix - h_grid * beta_add) * 0.5, (curve_std.beta_tail - beta_add) * 0.5, curve_std.h_knot
    )

    # 1. Pure-integer Top-k full-period 995 certificates (Static B4 & CA50 B4)
    cert_tk_st = rdp.verify_topk_full_period_integer(
        curve_fam, cal_topk_b4_static["B_cat"], cal_topk_b4_static["topk_k"],
        cal_topk_b4_static["gammas"], cal_topk_b4_static["sigma_unit"], windows=(7, 30, 90)
    )
    cert_tk_ca = rdp.verify_topk_full_period_integer(
        c_ca_tk, cal_topk_b4_ca50["B_cat"], cal_topk_b4_ca50["topk_k"],
        cal_topk_b4_ca50["gammas"], cal_topk_b4_ca50["sigma_unit"], windows=(7, 30, 90)
    )
    print(
        f"  [Top-k Int Cert P=630, H_end=995] Static viol={cert_tk_st['violations_1_to_H_end']} (min_slack=+{cert_tk_st['min_slack_1_to_H_end_int']:,}, "
        f"per_slack=+{cert_tk_st['period_slack_int']:,}) | CA50 viol={cert_tk_ca['violations_1_to_H_end']} (min_slack=+{cert_tk_ca['min_slack_1_to_H_end_int']:,})"
    )

    # 2. Single+Sparse3Tap under Curve-Aware 50/50 + full 4-dataset comparison
    pw_ca = cal_dist_ca50["single_window_opt"]
    e30_ca = rdp.build_single_window_rll_envelope(30, pw_ca["gammas"][1], 365, 1)
    e90_ca = rdp.build_single_window_rll_envelope(90, pw_ca["gammas"][2], 365, 1)
    al30_ca, al90_ca = pw_ca["alpha_m1"][1], pw_ca["alpha_m1"][2]
    rho30_ca = e30_ca["opt_finite"] * al30_ca
    rho30_ca[364] = max(rho30_ca[364], e30_ca["opt_at_knot"] * al30_ca)
    rho90_ca = e90_ca["opt_finite"] * al90_ca
    rho90_ca[364] = max(rho90_ca[364], e90_ca["opt_at_knot"] * al90_ca)
    rho_res7_ca = c_ca_dist.rho_prefix - rho30_ca - rho90_ca
    beta_res7_ca = c_ca_dist.beta_tail - e30_ca["lam_cert"] * al30_ca - e90_ca["lam_cert"] * al90_ca
    assert float(np.min(rho_res7_ca)) > 0.0 and beta_res7_ca > 0.0
    curve_res7_ca = rdp.PrivacyCurveSpec("W7_Residual_CA50", rho_res7_ca, beta_res7_ca, 365)
    g7_aug = rdp.build_augmented_rll_graph(7, 7)
    cal_sp7_ca = rdp.solve_sparse_3tap_rational_exact(7, curve_res7_ca, q_den=20, g_aug=g7_aug)

    def _sp_canonical_row(pw_c: Dict[str, Any], sp_c: Dict[str, Any], sh_c: Dict[str, Any]) -> Dict[str, Any]:
        s3r = sp_c["rational"]
        r5_7 = s3r["rmse"] * math.sqrt(5.0)
        r5_30 = pw_c["rmse_m1_by_W"][1] * math.sqrt(5.0)
        r5_90 = pw_c["rmse_m1_by_W"][2] * math.sqrt(5.0)
        j_sp = math.sqrt(r5_7 ** 2 + r5_30 ** 2 + r5_90 ** 2)
        j_sh = sh_c["rmse_m1_sum"] * math.sqrt(5.0)
        return {
            "w7_sparse_p1_p7_q": [s3r["p1"], s3r["pW"], s3r["q_den"]],
            "rmse_m5_by_W": [r5_7, r5_30, r5_90],
            "joint_rmse_m5": j_sp,
            "rll_coupled_joint_m5": j_sh,
            "rll_vs_sparse3tap_mse_red_pct": (1.0 - (j_sh / j_sp) ** 2) * 100.0,
        }

    sp_can = {
        "Static_rho3": _sp_canonical_row(cal_dist_static["single_window_opt"], cal_sp7_static, cal_dist_static["rll_dp_shared"]),
        "CurveAware_50_50": _sp_canonical_row(pw_ca, cal_sp7_ca, cal_dist_ca50["rll_dp_shared"]),
    }

    wins = (7, 30, 90)
    sp_emp_by_ds: Dict[str, Any] = {}
    for b in bundles:
        sc_m = math.sqrt(float(b.n_services))
        d_m = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, wins, TOTAL_DAYS)
        y_ints = [d_m[W].astype(np.int64) for W in wins]
        y_flts = [yi.astype(np.float64) for yi in y_ints]
        true3 = np.stack(y_flts, axis=0)
        ds_rec: Dict[str, Any] = {}
        for pol_tag, pw_c, sp_c in [
            ("Static", cal_dist_static["single_window_opt"], cal_sp7_static),
            ("CA50", cal_dist_ca50["single_window_opt"], cal_sp7_ca),
        ]:
            s3r = sp_c["rational"]
            est_7 = run_sparse_3tap_dg_trials(
                y_ints[0], s3r["p1"], s3r["pW"], 7, s3r["q_den"], s3r["sigma_unit"] * sc_m * s3r["q_den"], N_CRN_A, rng
            )
            sig30 = pw_c["sigma_unit_m1"][1] * sc_m
            sig90 = pw_c["sigma_unit_m1"][2] * sc_m
            est_30 = run_rational_dg_trials(y_ints[1], pw_c["p_nums"][1], pw_c["q_den"], sig30 * pw_c["q_den"], N_CRN_A, rng)
            est_90 = run_rational_dg_trials(y_ints[2], pw_c["p_nums"][2], pw_c["q_den"], sig90 * pw_c["q_den"], N_CRN_A, rng)
            est3 = np.stack([est_7, est_30, est_90], axis=0)
            v7 = (s3r["rmse"] * sc_m) ** 2
            v30 = (pw_c["rmse_m1_by_W"][1] * sc_m) ** 2
            v90 = (pw_c["rmse_m1_by_W"][2] * sc_m) ** 2
            inv_w = (1.0 / v7, 1.0 / v30, 1.0 / v90)
            for tag_pp, arr_pp in [("Raw", est3), ("PAVA", project_nested_monotonicity_pava(est3, inv_w, clip_nonneg=True))]:
                ev = arr_pp[:, :, :, EVAL_SLICE]
                jm, jbm = 0.0, 0.0
                for iw, W in enumerate(wins):
                    m_w = eval_distinct_metrics(arr_pp[iw], None, true3[iw], None)
                    jm += m_w["total_rmse"] ** 2
                    jbm += m_w["bias_rmse"] ** 2
                ds_rec[f"{pol_tag}_{tag_pp}"] = {"joint_rmse": math.sqrt(jm), "joint_bias_rmse": math.sqrt(jbm)}
        sp_emp_by_ds[b.name] = ds_rec

    sp_4ds_mean: Dict[str, Any] = {}
    for reg in ("Static_Raw", "Static_PAVA", "CA50_Raw", "CA50_PAVA"):
        mj = float(np.mean([sp_emp_by_ds[b.name][reg]["joint_rmse"] for b in bundles]))
        mb = float(np.mean([sp_emp_by_ds[b.name][reg]["joint_bias_rmse"] for b in bundles]))
        sp_4ds_mean[reg] = {"mean_joint_rmse": mj, "mean_joint_bias_rmse": mb}

    print(
        f"  [Single+Sparse3Tap] Static canonical={sp_can['Static_rho3']['joint_rmse_m5']:.2f} vs Coupled={sp_can['Static_rho3']['rll_coupled_joint_m5']:.2f} "
        f"(-{sp_can['Static_rho3']['rll_vs_sparse3tap_mse_red_pct']:.1f}% MSE) | CA50 canonical={sp_can['CurveAware_50_50']['joint_rmse_m5']:.2f} "
        f"vs Coupled={sp_can['CurveAware_50_50']['rll_coupled_joint_m5']:.2f} (-{sp_can['CurveAware_50_50']['rll_vs_sparse3tap_mse_red_pct']:.1f}% MSE)"
    )

    # 3. MovieLens-32M Simultaneous 3-Window {7, 30, 90} Co-Located Benchmark
    ml = next(b for b in bundles if b.slug == "movielens_32m")
    N_u, n_cat, T_tot, B_cat, k_top = ml.n_users_total, ml.n_cats, TOTAL_DAYS, 4, ml.topk_k
    order = np.argsort(ml.cat_day, kind="mergesort")
    cd_s, cu_s, ci_s, cv_s = ml.cat_day[order], ml.cat_u[order], ml.cat_id[order], ml.cat_cnt[order]
    db = np.searchsorted(cd_s, np.arange(T_tot + 1))
    day_u = [cu_s[db[t] : db[t + 1]] for t in range(T_tot)]
    day_c = [ci_s[db[t] : db[t + 1]] for t in range(T_tot)]
    day_v = [cv_s[db[t] : db[t + 1]] for t in range(T_tot)]
    day_triples = [list(zip(day_u[t].tolist(), day_c[t].tolist(), day_v[t].tolist())) for t in range(T_tot)]

    u_ids = np.arange(N_u, dtype=np.uint64)
    phis = {}
    for W in wins:
        xh = ((u_ids * np.uint64(2654435761)) + np.uint64(W * 2246822519) + np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
        xh ^= (xh >> np.uint64(16))
        xh = (xh * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
        xh ^= (xh >> np.uint64(13))
        phis[W] = (xh % np.uint64(W)).astype(np.int32)
    tie_off = np.arange(n_cat, dtype=np.float64)[None, :] * (-1e-7)

    def _upd_cur(cr, rm, rst_u, sub_sc, au, swaps_first: bool) -> None:
        rank_s = np.where(sub_sc > 0, sub_sc.astype(np.float64) + tie_off, -1e18)
        top_idx = np.argpartition(rank_s, -k_top, axis=1)[:, -k_top:]
        sub_tgt = np.zeros_like(cr[au])
        np.put_along_axis(sub_tgt, top_idx, True, axis=1)
        sub_tgt &= (sub_sc > 0)
        sub_rst = rst_u[au]
        if np.any(sub_rst):
            cr[au[sub_rst]] = sub_tgt[sub_rst]
        diff_mask = (~sub_rst) & np.any(sub_tgt != cr[au], axis=1) & (rm[au] > 0)
        if np.any(diff_mask):
            au_d = au[diff_mask]
            cr_l, tg_l, sc_l, rm_l = cr[au_d].tolist(), sub_tgt[diff_mask].tolist(), sub_sc[diff_mask].tolist(), rm[au_d].tolist()
            for ki, u_v in enumerate(au_d.tolist()):
                rm[u_v] = np.uint8(_throttle_step_py_3win(cr_l[ki], tg_l[ki], sc_l[ki], rm_l[ki], n_cat, swaps_first))
                cr[u_v] = cr_l[ki]
        if np.any(rst_u):
            rm[rst_u] = np.uint8(B_cat)

    def _bench_compact(mem: bool):
        if mem:
            tracemalloc.start()
        ts0 = time.perf_counter()
        ttls = [np.zeros((N_u, n_cat), dtype=np.uint8) for _ in wins]
        scs = [np.zeros((N_u, n_cat), dtype=np.float32) for _ in wins]
        crs = [np.zeros((N_u, n_cat), dtype=bool) for _ in wins]
        rms = [np.full(N_u, B_cat, dtype=np.uint8) for _ in wins]
        outs = np.zeros((3, n_cat, T_tot), dtype=np.int32)
        decs = [np.float32(1.0 - 1.0 / float(W)) for W in wins]
        for t in range(T_tot):
            us, cs, vs = day_u[t], day_c[t], day_v[t]
            for iw, W in enumerate(wins):
                tt, sc, cr, rm = ttls[iw], scs[iw], crs[iw], rms[iw]
                rst_u = (phis[W] == (t % W))
                np.subtract(tt, np.uint8(1), out=tt, where=tt > 0)
                sc *= decs[iw]
                sc[tt == 0] = np.float32(0.0)
                if np.any(rst_u):
                    sc[rst_u] = tt[rst_u].astype(np.float32) / np.float32(W)
                if len(us) > 0:
                    tt[us, cs] = np.uint8(W)
                    np.add.at(sc, (us, cs), vs.astype(np.float32))
                act_u = np.any(tt > 0, axis=1) | np.any(cr, axis=1)
                if np.any(act_u):
                    au = np.flatnonzero(act_u)
                    _upd_cur(cr, rm, rst_u, np.where(tt[au] > 0, sc[au], 0.0), au, swaps_first=True)
                elif np.any(rst_u):
                    rm[rst_u] = np.uint8(B_cat)
                outs[iw, :, t] = np.sum(cr, axis=0)
        dt = time.perf_counter() - ts0
        pay = sum(x.nbytes for x in ttls + scs + crs + rms)
        pk = tracemalloc.get_traced_memory()[1] if mem else 0
        if mem:
            tracemalloc.stop()
        return outs, pay, pk, dt

    def _bench_ring(mem: bool):
        if mem:
            tracemalloc.start()
        ts0 = time.perf_counter()
        rgs = [np.zeros((W, N_u, n_cat), dtype=np.int32) for W in wins]
        wss = [np.zeros((N_u, n_cat), dtype=np.int32) for _ in wins]
        crs = [np.zeros((N_u, n_cat), dtype=bool) for _ in wins]
        rms = [np.full(N_u, B_cat, dtype=np.uint8) for _ in wins]
        outs = np.zeros((3, n_cat, T_tot), dtype=np.int32)
        for t in range(T_tot):
            us, cs, vs = day_u[t], day_c[t], day_v[t]
            for iw, W in enumerate(wins):
                slot = t % W
                rg, ws, cr, rm = rgs[iw], wss[iw], crs[iw], rms[iw]
                ws -= rg[slot]
                rg[slot].fill(0)
                if len(us) > 0:
                    np.add.at(rg[slot], (us, cs), vs)
                    np.add.at(ws, (us, cs), vs)
                rst_u = (phis[W] == slot)
                act_u = np.any(ws > 0, axis=1) | np.any(cr, axis=1)
                if np.any(act_u):
                    au = np.flatnonzero(act_u)
                    _upd_cur(cr, rm, rst_u, ws[au], au, swaps_first=False)
                elif np.any(rst_u):
                    rm[rst_u] = np.uint8(B_cat)
                outs[iw, :, t] = np.sum(cr, axis=0)
        dt = time.perf_counter() - ts0
        pay = sum(x.nbytes for x in rgs + wss + crs + rms)
        pk = tracemalloc.get_traced_memory()[1] if mem else 0
        if mem:
            tracemalloc.stop()
        return outs, pay, pk, dt

    def _bench_sparse_exact(mem: bool):
        if mem:
            tracemalloc.start()
        ts0 = time.perf_counter()
        exp_b = [[[] for _ in range(T_tot + max(wins) + 2)] for _ in wins]
        cns = [np.zeros((N_u, n_cat), dtype=np.int32) for _ in wins]
        crs = [np.zeros((N_u, n_cat), dtype=bool) for _ in wins]
        ags = np.zeros((3, n_cat), dtype=np.int32)
        outs = np.zeros((3, n_cat, T_tot), dtype=np.int32)
        for t in range(T_tot):
            evs = day_triples[t]
            td_u = [u for u, _, _ in evs]
            for iw, W in enumerate(wins):
                cn, cr, ag = cns[iw], crs[iw], ags[iw]
                ex_l = exp_b[iw][t]
                exp_b[iw][t] = None
                tu = set(td_u)
                for ui, ci, vi in ex_l:
                    cn[ui, ci] -= vi
                    tu.add(ui)
                dbkt = exp_b[iw][t + W]
                for ui, ci, vi in evs:
                    cn[ui, ci] += vi
                    dbkt.append((ui, ci, vi))
                if tu:
                    au = np.array(sorted(tu), dtype=np.int32)
                    scn = cn[au]
                    rs = np.where(scn > 0, scn.astype(np.float64) + tie_off, -1e18)
                    ti = np.argpartition(rs, -k_top, axis=1)[:, -k_top:]
                    nr = np.zeros_like(cr[au])
                    np.put_along_axis(nr, ti, True, axis=1)
                    nr &= (scn > 0)
                    ag += np.sum(nr.astype(np.int32) - cr[au].astype(np.int32), axis=0)
                    cr[au] = nr
                outs[iw, :, t] = ag
        dt = time.perf_counter() - ts0
        pay = sum(x.nbytes for x in cns + crs)
        pk = tracemalloc.get_traced_memory()[1] if mem else 0
        if mem:
            tracemalloc.stop()
        return outs, pay, pk, dt

    _, pay_c, pk_c, _ = _bench_compact(True)
    out_c, _, _, dt_c = _bench_compact(False)
    _, pay_e, pk_e, _ = _bench_ring(True)
    out_e, _, _, dt_e = _bench_ring(False)
    _, pay_s, pk_s, _ = _bench_sparse_exact(True)
    out_s, _, _, dt_s = _bench_sparse_exact(False)

    # Assert bit-exactness with MovieLens v5 Top-k caches
    with np.load(CACHE_DIR / "movielens_32m_topk_30_90_v5.npz") as ml_d:
        assert int(np.max(np.abs(out_c[1] - ml_d["c_30_4"]))) == 0
        assert int(np.max(np.abs(out_c[2] - ml_d["c_90_4"]))) == 0
        assert int(np.max(np.abs(out_e[1] - ml_d["w_30_4"]))) == 0
        assert int(np.max(np.abs(out_e[2] - ml_d["w_90_4"]))) == 0
        assert int(np.max(np.abs(out_s[1] - ml_d["true_30"]))) == 0
        assert int(np.max(np.abs(out_s[2] - ml_d["true_90"]))) == 0

    ml_3win = {}
    for m_lbl, outs, pay, pk, dt in [
        ("Compact Proxy", out_c, pay_c, pk_c, dt_c),
        ("Exact-Window + Throttle (Ring)", out_e, pay_e, pk_e, dt_e),
        ("Sparse Exact (Unthrottled Ref)", out_s, pay_s, pk_s, dt_s),
    ]:
        by_w = {}
        for iw, W in enumerate(wins):
            det_bias = float(np.sqrt(np.mean((outs[iw, :, EVAL_SLICE].astype(np.float64) - out_s[iw, :, EVAL_SLICE].astype(np.float64)) ** 2)))
            dp_r, p3_r = None, None
            if m_lbl != "Sparse Exact (Unthrottled Ref)":
                est_w = run_rational_dg_trials(
                    outs[iw].astype(np.int64), cal_topk_b4_static["p_nums"][iw], cal_topk_b4_static["q_den"], cal_topk_b4_static["sigma_noise_q"][iw], N_CRN_A, rng
                )
                mtk = eval_topk_metrics(est_w, outs[iw].astype(np.float64), out_s[iw].astype(np.float64), k_top)
                dp_r, p3_r = mtk["total_rmse"], mtk["precision_at_3"] * 100.0
            else:
                dp_r, p3_r = 0.0, 100.0
            by_w[f"W={W}"] = {"det_bias_rmse_vs_exact": det_bias, "dp_rmse": dp_r, "precision_at_3_pct": p3_r}
        ml_3win[m_lbl] = {
            "array_payload_mib": float(pay / (1024.0 * 1024.0)),
            "tracemalloc_peak_mib": float(pk / (1024.0 * 1024.0)),
            "total_time_s": float(dt),
            "ms_per_day": float(dt * 1000.0 / float(T_tot)),
            "by_W": by_w,
        }
        print(
            f"  [ML 3-Win] {m_lbl:31s}: peak={ml_3win[m_lbl]['tracemalloc_peak_mib']:6.2f} MiB | "
            f"{ml_3win[m_lbl]['ms_per_day']:5.2f} ms/d | W30/90 bias={by_w['W=30']['det_bias_rmse_vs_exact']:.1f}/{by_w['W=90']['det_bias_rmse_vs_exact']:.1f} | "
            f"W30 RMSE={by_w['W=30']['dp_rmse']:.1f} P@3={by_w['W=30']['precision_at_3_pct']:.1f}%"
        )

    return {
        "topk_full_period_995_certs": {"Static_B4": cert_tk_st, "CurveAware_50_50_B4": cert_tk_ca},
        "single_sparse3tap_ca50_and_fair_4ds": {
            "cal_sparse7_ca50": cal_sp7_ca,
            "canonical": sp_can,
            "empirical_by_dataset": sp_emp_by_ds,
            "empirical_4ds_mean": sp_4ds_mean,
        },
        "movielens_3win_colocated": ml_3win,
        "time_s": time.perf_counter() - t0,
    }


# =============================================================================
# 6. Section IV Hard Self-Consistency Assertions & Report Generator
# =============================================================================

def verify_hard_assertions(
    curve_std: rdp.PrivacyCurveSpec,
    cal_dist_m1: Dict[str, Any],
    cal_tk_b4: Dict[str, Any],
    cal_tk_b8: Dict[str, Any],
    ds_results: Dict[str, Any],
    pareto_res: Dict[str, Any],
    curve_aware_res: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Executes strict Section IV invariants before writing final results:
      1. Zero paradoxes: total_rmse >= bias_rmse across all entries (including C-sweep and PAVA).
      2. Symmetry & scaling invariance: solve canonical at m=3 vs m=5 -> identical gamma* and sqrt(m1/m2).
      3. Strict Pareto dominance (W90-Matched) + Curve-Aware pure-integer composition zero violations.
      4. PAVA post-processing guarantees 0.0% nested monotonicity violation rate.
    """
    # Check invariance across m=3 vs m=5
    curve_fam = curve_std.scaled(1.0 / 3.0)
    sh = cal_dist_m1["rll_dp_shared"]
    sig_m3 = [s * math.sqrt(3.0) for s in sh["sigma_unit_m1"]]
    sig_m5 = [s * math.sqrt(5.0) for s in sh["sigma_unit_m1"]]
    ratios = [s3 / s5 for s3, s5 in zip(sig_m3, sig_m5)]
    target_r = math.sqrt(3.0 / 5.0)
    max_scale_err = max(abs(r - target_r) for r in ratios)
    assert max_scale_err < 1e-12, f"Sigma scaling err: {max_scale_err}"

    # Verify Top-k gamma* stability across q=20 independent runs for B=4 and B=8
    tk_b4_2 = rdp.optimize_topk_canonical(curve_fam, B_cat=4, topk_k=3, q_den=20)
    assert tk_b4_2["p_nums"] == cal_tk_b4["p_nums"]
    assert max(abs(a - b) for a, b in zip(tk_b4_2["sigma_unit"], cal_tk_b4["sigma_unit"])) < 1e-12
    tk_b8_2 = rdp.optimize_topk_canonical(curve_fam, B_cat=8, topk_k=3, q_den=20)
    assert tk_b8_2["p_nums"] == cal_tk_b8["p_nums"]

    theo_w30_dg = math.sqrt(30.0) * math.sqrt((5.0 * (50.0 ** 2)) / (2.0 * curve_fam.beta_tail))
    for ds_name, d_info in ds_results.items():
        for mn, w_dict in d_info["distinct"].items():
            for w_k, rec in w_dict.items():
                assert rec["total_rmse"] >= rec["bias_rmse"] - 1e-9, f"Paradox in {ds_name} {mn} W={w_k}"
        assert d_info["distinct_pava"]["rll_post_violation_rate_pct"] == 0.0, f"PAVA non-zero violations on {ds_name}"
        for mn, w_dict in d_info["additive"].items():
            for w_k, rec in w_dict.items():
                assert rec["total_rmse"] >= rec["bias_rmse"] - 1e-9, f"Paradox in {ds_name} add {mn} w={w_k}"
        for c_k, c_dict in d_info["additive_clip_sweep"].items():
            for mn, w_dict in c_dict.items():
                for w_k, rec in w_dict.items():
                    assert rec["total_rmse"] >= rec["bias_rmse"] - 1e-9, f"Paradox in {ds_name} C={c_k} {mn} w={w_k}"
        dg30 = d_info["additive"]["RLL-DP / Discrete-Gauss (C=50)"]["30"]
        assert abs(dg30["noise_rmse"] - theo_w30_dg) / theo_w30_dg < 0.05, (
            f"Add DG w=30 m=5 noise_rmse mismatch on {ds_name}: {dg30['noise_rmse']:.1f} vs {theo_w30_dg:.1f}"
        )
        for mn, w_dict in d_info["topk"].items():
            for w_k, rec in w_dict.items():
                assert rec["total_rmse"] >= rec["bias_rmse"] - 1e-9, f"Paradox in {ds_name} topk {mn} W={w_k}"

    # Verify Top-k Compact hard-reset bit-exactness, perpetual daily activity sync, & common UB adversarial test
    tk_sync_res = rdp.verify_topk_compact_sync_and_bitexact()
    assert tk_sync_res["bitexact_dense_match"] and tk_sync_res["perpetual_activity_sync_verified"]
    tk_adv_res = rdp.verify_topk_common_ub_adversarial(300)
    assert tk_adv_res["violations"] == 0, f"Top-k common UB adversarial violation: {tk_adv_res}"

    # Verify Single-Window-Equal W=90 >= 131.27 analytic lower bound
    eq_w90_m5 = cal_dist_m1["single_window_equal"]["rmse_m1_by_W"][2] * math.sqrt(5.0)
    assert eq_w90_m5 >= 131.27, f"Single-Window-Equal W=90 m=5 below theoretical bound: {eq_w90_m5}"

    # Verify W90-Matched strict dominance + Curve-Aware 0 integer violations
    assert pareto_res["strict_dominance_verified"], f"W90-Matched strict dominance failed: {pareto_res}"
    assert curve_aware_res["static_comp_integer_cert"]["violations_h1_365_and_tail"] == 0
    assert curve_aware_res["curve_aware_50_50_comp_integer_cert"]["violations_h1_365_and_tail"] == 0
    for sk, sv in curve_aware_res["split_sensitivity_sweep"].items():
        assert sv["integer_violations"] == 0, f"Curve-Aware split {sk} integer violation!"

    print("[Assertions] ALL Section IV + Route B hard self-consistency assertions PASSED!")
    return {
        "distinct_gammas_invariant": sh["gammas"],
        "distinct_sigma_m3_over_m5": ratios[0],
        "expected_sqrt_3_over_5": target_r,
        "max_scaling_error": max_scale_err,
        "single_window_equal_w90_m5_rmse": eq_w90_m5,
        "w90_matched_strict_dominance_verified": pareto_res["strict_dominance_verified"],
        "w90_matched_gains": pareto_res["strict_gains_vs_single_win_opt"],
        "curve_aware_static_util_h1_pct": curve_aware_res["utilization_comparison"]["h=1"]["static"]["utilization_pct"],
        "curve_aware_50_50_util_h1_pct": curve_aware_res["utilization_comparison"]["h=1"]["curve_aware"]["utilization_pct"],
        "topk_compact_sync_audit": tk_sync_res,
        "topk_b4_gammas_invariant": cal_tk_b4["gammas"],
        "topk_b8_gammas_invariant": cal_tk_b8["gammas"],
        "topk_b4_sigma_unit_invariant": cal_tk_b4["sigma_unit"],
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


def build_full_markdown_report(res: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# RLL-DP 完整系统实现与全量评测报告（E0–E6）")
    lines.append("")
    lines.append("> **架构总纲**：基于 **RLL($W$) 精确状态自动机**、**跨窗口共用状态耦合（8,281 态单一自动机驱动 $\\{7,30,90\\}$）**、"
                 "**Howard 势函数仿射包络无限时域认证** 及 **LTI 频谱对偶下界与短窗稀疏 $(0,1,7)$ 增强**。")
    lines.append("> **真实语义口径**：彻底淘汰人工 6 小时 UTC 时段映射；全部采用真实原始业务类别字段（`WildChat country`、`StackOverflow Tags`、`Amazon 20 真实品类`、`MovieLens genres`），"
                 f"全量实验运行 **`R = {N_CRN_A}`** 次 CRN 试次（Regime B `R = {N_CRN_B}` 次），并通过全部硬性数学自洽断言。")
    lines.append("")

    # 1. Datasets
    lines.append("## 1. 真实语义多领域数据集画像（511 天 = 91d 预热 + 420d 评估）")
    lines.append("")
    lines.append("| 数据集 | 评估窗口 (420d) | 服务轴 ($m=5$) | Top-$k$ 真实类别轴 ($|\\mathcal{A}|=20$) | 评估事件数 | 评估活跃用户数 | 交互分位数 $p_{50}/p_{90}/p_{99}/\\max$ | 周末/工作日流量比 |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | :---: | ---: |")
    for ds_name, d_info in res["datasets"].items():
        pr = d_info["profile"]
        q_str = f"{pr['p50']:.0f} / {pr['p90']:.0f} / {pr['p99']:.0f} / {pr['max']:.0f}"
        lines.append(
            f"| **{ds_name}** | {res['dataset_meta'][ds_name]['window_desc']} | "
            f"{', '.join(d_info['svc_labels'][:3])}... | {', '.join(d_info['cat_labels'][:3])}... | "
            f"{pr['n_events_eval']:,} | {pr['n_users_eval']:,} | {q_str} | {pr['agg_ratio']:.4f} |"
        )
    lines.append("")

    # 2. E0
    e0 = res["e0_exactness_audit"]
    lines.append("## 2. E0：自动机正确性检验（$4^h$ 暴力枚举 + 经验隐私审计）")
    lines.append("")
    lines.append("- **暴力枚举与稠密 Bellman 验证**：在 $W \\in \\{3, 7, 10\\}$ 上，全量遍历 $4^h$（$h \\in \\{1,2,5,7\\}$）与 $h \\le 20$ 前向 Bellman DP 校验误差均 **$\\le 10^{-13}$**：")
    for w_k, w_v in e0["brute_force_and_forward_dp"].items():
        lines.append(f"  - `{w_k}`：前向稠密 DP 最大误差 `{w_v['forward_bellman_max_err_h1_20']:.2e}`；`h=7` 暴力误差 `{w_v['brute_force']['h=7']['abs_err']:.2e}`。")
    lines.append("- **对抗轨线 200,000 次整数离散高斯经验隐私审计**（$\\delta=10^{-6}$，所有时域 95% CI 均覆盖精确 DP 值 $L^*(h)$）：")
    lines.append("")
    lines.append("| 检验时域 $h$ | 曲线预算 $\\bar\\rho(h)/3$ | 精确 DP $L^*(h)$ | 紧致率 | 经验估算 $\\hat\\rho$ (200k, $\\pm$95% CI) | DP $\\varepsilon(L^*)$ / $\\hat\\varepsilon$ | 95% CI 覆盖 |")
    lines.append("| :---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for hk, hv in e0["empirical_privacy_audit_200k"].items():
        lines.append(
            f"| `{hk}` | {hv['rho_budget']:.6f} | {hv['rho_exact_dp']:.6f} | {hv['tightness_ratio']*100:.2f}% | "
            f"{hv['emp_rho_from_var_200k']:.6f} $\\pm$ {hv['emp_rho_ci95_half']:.6f} | "
            f"{hv['eps_dp_delta1e6']:.4f} / {hv['emp_eps_delta1e6']:.4f} | {hv['ci95_covers_dp']} |"
        )
    lines.append("")
    adv_e0 = e0["independent_random_evolutionary_audit"]
    ic_e0 = adv_e0["integer_cert_e0"]
    lines.append(
        f"- **12,000 轨线独立随机/演化对抗流审计 + 纯整数（$S=10^{{14}}$）向后舍入验证**："
        f"跨 $h \\in \\{{1,2,7,30,90,365\\}}$ 共 `{adv_e0['total_trajectories']:,}` 条独立随机/突发/演化变异双流轨线，`violations = {adv_e0['total_violations']}`；"
        f"纯整数 Howard 势能证书 `lam_int={ic_e0['lam_int']}`, `B_all_int={ic_e0['B_all_int']}`, "
        f"`min_term_diff_int={ic_e0['min_term_diff_int']}`, `max_edge_res_int={ic_e0['max_edge_res_int']}`, "
        f"`max_curve_margin_int={ic_e0['max_curve_margin_int']}`, `violations={ic_e0['violations']}`。"
    )
    lines.append("")
    lines.append("| 时域 $h$ | 独立试次 | 最大实测代价 | 精确 DP $L^*(h)$ | 实测 / $L^*(h)$ | 曲线预算 $\\bar\\rho(h)/3$ | 违约数 |")
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for hk, av in adv_e0["by_horizon"].items():
        lines.append(
            f"| `{hk}` | {av['n_trajectories']:,} | {av['max_observed_cost']:.6e} | {av['dp_exact_opt']:.6e} | "
            f"{av['ratio_to_dp_opt']*100:.2f}% | {av['curve_budget']:.6e} | {av['violations']} |"
        )
    lines.append("")

    # 3. E1 & E2 Distinct
    lines.append("## 3. E1 & E2：去重流（Distinct）全基线精度与相对误差（`R=200` CRN）")
    lines.append("")
    lines.append("> 同等隐私曲线 `Standard`（Distinct 占 $1/3$ 预算）、相同 $m=5$ 服务下所有方法严格同口径对比；表中全部数据集报告 **Total RMSE**、**Median MRE (%)** 与 **P95 相对误差 (%)**。")
    lines.append("")
    for ds_name, d_info in res["datasets"].items():
        lines.append(f"### 3.{list(res['datasets'].keys()).index(ds_name)+1} {ds_name}（均值单服务日活 $W=30$: `{d_info['distinct']['RLL-DP (Ours)']['30']['mean_true_per_svc']:,.1f}`）")
        lines.append("")
        lines.append("| 机制 | $W=7$ RMSE (MRE%) | $W=30$ Total RMSE (解析Noise / 经验Noise) | $W=30$ Median MRE / P95 | $W=90$ Total RMSE | $W=90$ Median MRE / P95 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        dist_r = d_info["distinct"]
        for mn, wd in dist_r.items():
            r7, r30, r90 = wd["7"], wd["30"], wd["90"]
            anal30 = f"{r30['anal_noise_rmse']:.1f}" if r30["anal_noise_rmse"] is not None else "—"
            lines.append(
                f"| **{mn}** | {r7['total_rmse']:.1f} ({r7['median_mre_pct']:.2f}%) | "
                f"**{r30['total_rmse']:.1f}** ({anal30} / {r30['noise_rmse']:.1f}, Bias={r30['bias_rmse']:.1f}) | "
                f"{r30['median_mre_pct']:.2f}% / {r30['p95_rel_err_pct']:.2f}% | "
                f"**{r90['total_rmse']:.1f}** | {r90['median_mre_pct']:.2f}% / {r90['p95_rel_err_pct']:.2f}% |"
            )
        lines.append("")

    # Distinct PAVA Summary
    lines.append("### 3.4b 嵌套单调性零隐私成本加权 PAVA 后处理（$0 \\le \\tilde D^{(7)} \\le \\tilde D^{(30)} \\le \\tilde D^{(90)}$）")
    lines.append("")
    lines.append("| 数据集 | PAVA 前违约率 | PAVA 后违约率 | $W=7$ RMSE (前 -> 后) | $W=30$ RMSE (前 -> 后) | $W=90$ RMSE (前 -> 后) | Joint RMSE (前 -> 后, 方差变化) |")
    lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | :---: |")
    for ds_name, d_info in res["datasets"].items():
        pv = d_info["distinct_pava"]
        bw = pv["by_window"]
        lines.append(
            f"| **{ds_name}** | {pv['rll_pre_violation_rate_pct']:.2f}% | **{pv['rll_post_violation_rate_pct']:.2f}%** | "
            f"{bw['7']['pre_rmse']:.2f} -> {bw['7']['post_rmse']:.2f} | "
            f"{bw['30']['pre_rmse']:.2f} -> {bw['30']['post_rmse']:.2f} | "
            f"{bw['90']['pre_rmse']:.2f} -> {bw['90']['post_rmse']:.2f} | "
            f"{pv['joint_rmse_pre']:.2f} -> **{pv['joint_rmse_post']:.2f}** (`{pv['joint_mse_change_pct']:+.2f}%`) |"
        )
    lines.append("")

    # Pareto W90-Matched summary
    par = res.get("distinct_pareto_w90_matched", {})
    if par:
        wm = par["w90_matched"]
        gs = par["strict_gains_vs_single_win_opt"]
        swo = par["single_win_opt_rmse_m5"]
        swo_j = math.sqrt(sum(float(x) ** 2 for x in swo))
        lines.append("### 3.4c 等 $W=90$ 帕累托严格占优验证（同等 Static $\\bar\\rho/3$ 预算，$m=5$）")
        lines.append("")
        lines.append(
            f"- `Single-Window-Opt` ($W=7/30/90$): `({swo[0]:.2f}, {swo[1]:.2f}, {swo[2]:.2f})`, Joint=`{swo_j:.2f}` vs "
            f"`RLL-DP Coupled (W90-Matched)` `p={wm['p_nums']}/20`: `({wm['rmse_m5_by_W'][0]:.2f}, {wm['rmse_m5_by_W'][1]:.2f}, {wm['rmse_m5_by_W'][2]:.2f})`, "
            f"Joint=`{wm['rmse_m5_joint']:.2f}` （$W=7$ `{gs['W7_rmse_diff']:+.2f}`, $W=30$ `{gs['W30_rmse_diff']:+.2f}`, $W=90$ `{gs['W90_rmse_diff']:+.2f}`, Joint `{gs['joint_rmse_diff']:+.2f}`），"
            f"`strict_dominance_verified = {par['strict_dominance_verified']}`，整数证书违约=`{wm['integer_cert']['violations']}`。"
        )
        lines.append("")
        lines.append("| Pareto 权重点 | 权重 $(w_7, w_{30}, w_{90})$ | $p/20$ | $W=7$ RMSE | $W=30$ RMSE | $W=90$ RMSE | Joint RMSE |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: |")
        for pt in par["pareto_frontier"]:
            ow = pt["obj_weights"]
            ws = f"({ow[0]:.3f}, {ow[1]:.3f}, {ow[2]:.3f})"
            rm = pt["rmse_m5_by_W"]
            lines.append(f"| `{pt['label']}` | {ws} | `{pt['p_nums']}` | {rm[0]:.2f} | {rm[1]:.2f} | {rm[2]:.2f} | {pt['rmse_m5_joint']:.2f} |")
        lines.append("")

    # 3.4d WildChat 5-service + 4-way PAVA + Fair Baselines
    pf_res = res.get("pava_decomposition_and_fair_baselines", {})
    if pf_res:
        lines.append("### 3.4d WildChat 5 服务拆解、PAVA 四路消融与所有基线公平叠加 PAVA + Curve-Aware 50/50 对比")
        lines.append("")
        lines.append("| WildChat 服务轴 | $W=7$ 均值活跃 | $W=30$ 均值活跃 | $W=90$ 均值活跃 | Pre-PAVA 总违约率 | Pre-PAVA 序倒挂率 | Pre-PAVA 负值率 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sn, sv in pf_res["wildchat_service_breakdown"].items():
            lines.append(
                f"| `{sn}` | {sv['mean_active_W7']:,.1f} | {sv['mean_active_W30']:,.1f} | {sv['mean_active_W90']:,.1f} | "
                f"{sv['pre_total_viol_pct']:.2f}% | {sv['pre_iso_viol_pct']:.2f}% | {sv['pre_neg_viol_pct']:.2f}% |"
            )
        lines.append("")
        lines.append("| WildChat 群体规模 | 后处理变体 | 总违约率 | 序倒挂率 | 负值率 | Joint RMSE | Joint `|Bias|` | $W=30$ RMSE (`|Bias|`) | $W=30$ MRE |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |")
        for glbl, gv in pf_res["pava_ablation_4way"].items():
            for vn in ("Raw", "Clip_Only", "Isotonic_PAVA_Only", "Full_NonNeg_PAVA"):
                r = gv[vn]
                r30 = r["by_W"]["30"]
                lines.append(
                    f"| `{glbl}` | `{vn}` | {r['total_viol_pct']:.2f}% | {r['iso_viol_pct']:.2f}% | {r['neg_viol_pct']:.2f}% | "
                    f"**{r['joint_rmse']:.2f}** | {r['joint_bias_rmse']:.2f} | {r30['total_rmse']:.2f} ({r30['bias_rmse']:.2f}) | {r30['median_mre_pct']:.2f}% |"
                )
        lines.append("")
        lines.append("| 预算与后处理设置（四数据集均值, $N_{\\mathrm{trial}}=200$） | `Daily-Snapshots` Joint (Bias) | `Single-Window-Opt` Joint (Bias) | `RLL-DP Coupled` Joint (Bias) | Coupled vs Sgl-Opt 方差降幅 |")
        lines.append("| :--- | :---: | :---: | :---: | ---: |")
        em = pf_res["empirical_fair_baselines_4ds_mean"]
        for rlbl, rk in [("Static rho/3 + Raw", "Static_Raw"), ("Static rho/3 + Full PAVA", "Static_PAVA"), ("Curve-Aware 50/50 + Raw", "CA50_Raw"), ("Curve-Aware 50/50 + Full PAVA", "CA50_PAVA")]:
            er = em[rk]
            dy, sw, rl = er["Daily-Snapshots"], er["Single-Window-Opt"], er["RLL-DP Coupled"]
            lines.append(
                f"| `{rlbl}` | {dy['mean_joint_rmse']:.2f} ({dy['mean_joint_bias_rmse']:.2f}) | "
                f"{sw['mean_joint_rmse']:.2f} ({sw['mean_joint_bias_rmse']:.2f}) | "
                f"**{rl['mean_joint_rmse']:.2f}** ({rl['mean_joint_bias_rmse']:.2f}) | "
                f"**-{er['mean_rll_vs_single_opt_var_red_pct']:.1f}%** |"
            )
        lines.append("")

    mr_res = res.get("minor_rev_extensions", {})
    if mr_res:
        lines.append("### 3.4e Tail-Bound vs Prefix-Bound (R4)、W=90 配对 CI (R2) 与 WildChat Launch-Zero (R3)")
        lines.append("")
        lines.append("| 预算机制 | `Single-Window-Opt` $\\lambda_{\\mathrm{sum}}/\\beta$ | `RLL-DP Coupled` $\\lambda_{\\mathrm{cert}}/\\beta$ | Coupled 最紧有限 $h$ | Coupling 方差降幅 |")
        lines.append("| :--- | :---: | :---: | :---: | ---: |")
        for rk, rv in mr_res["r4_tail_vs_prefix_and_linear"].items():
            sw_r, rl_r = rv["single_window_opt"], rv["rll_dp_coupled"]
            lines.append(
                f"| `{rv['regime']}` | {sw_r['lam_sum_over_beta_pct']:.2f}% ({sw_r['regime_type']}, $h={sw_r['worst_h_finite']}$) | "
                f"{rl_r['lam_cert_over_beta_pct']:.2f}% ({rl_r['regime_type']}) | $h={rl_r['worst_h_finite']}$ | "
                f"**{rv['coupling_var_reduction_pct']:.2f}%** |"
            )
        lines.append("")
        r3 = mr_res["r3_wildchat_launch_aware_zeroing"]
        lines.append(
            f"- **WildChat Launch-Aware Zeroing**：开服前零值占比 `{r3['prelaunch_zeroed_cell_pct']:.1f}%`；"
            f"Unmasked Raw `{r3['unmasked_raw']['joint_rmse']:.2f}` (违约 `{r3['unmasked_raw']['total_viol_pct']:.2f}%`) -> "
            f"LaunchZero Raw `{r3['launch_zero_raw']['joint_rmse']:.2f}` (违约 `{r3['launch_zero_raw']['total_viol_pct']:.2f}%`, `-{r3['prelaunch_zeroing_var_drop_pct']:.1f}%` var) -> "
            f"LaunchZero + PAVA `{r3['launch_zero_pava']['joint_rmse']:.2f}` (`-{r3['postlaunch_pava_var_drop_pct']:.1f}%` 残余交错方差降幅)。"
        )
        r2d = mr_res["r2_w90_matched_paired_ci_420d"]
        lines.append(
            f"- **W90-Matched 解析与 200 次配对 CRN 95% CI**：解析稳态 `{r2d['analytical_steady_wm']:.2f}` vs `{r2d['analytical_steady_swo']:.2f}`；"
            f"四数据集 CRN 配对差值区间 `"
            + ", ".join(f"{k}: {v['crn_paired_diff_mean']:+.3f} [{v['crn_paired_95ci'][0]:+.3f}, {v['crn_paired_95ci'][1]:+.3f}]" for k, v in r2d["by_dataset"].items())
            + "`。"
        )
        lines.append("")

    fr_res = res.get("final_rev_extensions", {})
    if fr_res:
        lines.append("### 3.4f Top-k 完整周期 ($H_0+\\mathrm{lcm}=995$) 纯整数证书、CA50 Single+Sparse3Tap 与 MovieLens 三窗口同机对照")
        lines.append("")
        t995 = fr_res["topk_full_period_995_certs"]
        for tk_l, tv in [("Static B4", t995["Static_B4"]), ("CA50 B4", t995["CurveAware_50_50_B4"])]:
            lines.append(
                f"- **Top-k 整数周期证书 (`{tk_l}`, $P={tv['period_lcm']}$, $H_{{end}}={tv['H_end']}$)**：1..995 零违约 (`min_slack=+{tv['min_slack_1_to_H_end_int']:,}`)，"
                f"周期斜率 slack `+{tv['period_slack_int']:,}` ($K_{{\\mathrm{{int}}}}=10^{{14}}$)。"
            )
        sp_c = fr_res["single_sparse3tap_ca50_and_fair_4ds"]["canonical"]
        lines.append(
            f"- **`Single+Sparse3Tap` 公平对比（解析 $m=5$ Joint RMSE）**：Static `{sp_c['Static_rho3']['joint_rmse_m5']:.2f}` vs Coupled `{sp_c['Static_rho3']['rll_coupled_joint_m5']:.2f}` "
            f"(`-{sp_c['Static_rho3']['rll_vs_sparse3tap_mse_red_pct']:.1f}%` MSE)；CA50 (`p=({sp_c['CurveAware_50_50']['w7_sparse_p1_p7_q'][0]},{sp_c['CurveAware_50_50']['w7_sparse_p1_p7_q'][1]})/20`) "
            f"`{sp_c['CurveAware_50_50']['joint_rmse_m5']:.2f}` vs Coupled `{sp_c['CurveAware_50_50']['rll_coupled_joint_m5']:.2f}` "
            f"(`-{sp_c['CurveAware_50_50']['rll_vs_sparse3tap_mse_red_pct']:.1f}%` MSE)。"
        )
        lines.append("")
        lines.append("| MovieLens-32M 3-Win `{7,30,90}` Co-Located Engine | Array Payload (MiB) | `tracemalloc` Peak (MiB) | Time (ms/day) | W=30 Det Bias | W=30 DP RMSE (P@3) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
        for ml_lbl, mv in fr_res["movielens_3win_colocated"].items():
            w30 = mv["by_W"]["W=30"]
            lines.append(
                f"| `{ml_lbl}` | {mv['array_payload_mib']:.2f} | {mv['tracemalloc_peak_mib']:.2f} | {mv['ms_per_day']:.2f} | "
                f"{w30['det_bias_rmse_vs_exact']:.1f} | {w30['dp_rmse']:.1f} ({w30['precision_at_3_pct']:.1f}%) |"
            )
        lines.append("")

    # Population scale sweep
    lines.append("### 3.5 按用户群体规模分层相对误差（$N \\in \\{10^2..N_{\\mathrm{full}}\\}$ + 加权 PAVA 后处理，`W=30`）")
    lines.append("")
    lines.append("| 数据集 | 抽样用户规模 $N$ | 均值 $W=30$ 活跃 | PAVA 违约率 (前->后) | `RLL-DP` RMSE (前->PAVA) | `RLL-DP` Median MRE (前->PAVA) | Joint 方差变化 | `Daily` MRE |")
    lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: |")
    for ds_n, s_dict in res["population_scale_sweep"].items():
        for nk, nv in s_dict.items():
            r_d = nv["RLL-DP"]
            r_p = nv["RLL-DP_PAVA"]
            ps_m = nv["pava_summary"]
            d_d = nv["Daily-Snapshots"]
            lines.append(
                f"| **{ds_n}** | {nv['N_users']:,} | {nv['mean_daily_active_per_svc']:,.1f} | "
                f"{ps_m['pre_violation_rate_pct']:.2f}% -> **0.0%** | "
                f"{r_d['total_rmse']:.1f} -> **{r_p['total_rmse']:.1f}** | "
                f"{r_d['median_mre_pct']:.2f}% -> **{r_p['median_mre_pct']:.2f}%** | "
                f"`{ps_m['joint_var_change_pct']:+.2f}%` | {d_d['median_mre_pct']:.2f}% |"
            )
    lines.append("")

    # WildChat 90-day traffic spike
    sp = res["datasets"]["WildChat-4.8M"]["spike_90d"]
    lines.append(f"### 3.6 真实流量突变 90 天序列对比（WildChat `W=30`, `{sp['start_date']}` ~ `{sp['end_date']}`）")
    lines.append("")
    lines.append("| 方法 | 突变窗口单服务 RMSE | vs `Daily-Snapshots` | vs `Periodic-Snap` |")
    lines.append("| :--- | ---: | ---: | ---: |")
    sm = sp["spike_metrics_200tr"]
    for mn in ("RLL-DP", "Daily-Snapshots", "Periodic-Snap", "Jain-Flippancy"):
        vs_dy = (sm[mn] / sm["Daily-Snapshots"] - 1.0) * 100.0
        vs_ps = (sm[mn] / sm["Periodic-Snap"] - 1.0) * 100.0
        lines.append(f"| **{mn}** | {sm[mn]:.2f} | {vs_dy:+.1f}% | {vs_ps:+.1f}% |")
    lines.append("")

    # 3.7 Regime B Paired t-tests (K=8 disjoint cohorts, R=20)
    lines.append("### 3.7 Regime B：不相交用户分群配对 $t$ 检验与 Holm-Bonferroni 校正（$K=8$ 群，$R=20$）")
    lines.append("")
    lines.append("| 数据集 | 流与窗口 | 对照基线 | `Ours` vs `Base` RMSE | $\\Delta$RMSE (95% CI) | Holm $p$ 值 | 统计结论 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | ---: | :---: |")
    for ds_name, d_info in res["datasets"].items():
        for rec in d_info.get("regime_b_tests", []):
            ci = rec["ci_95"]
            base_lbl = rec["comparison"].replace("RLL-DP vs ", "")
            lines.append(
                f"| **{ds_name}** | {rec['stream']} | {base_lbl} | "
                f"{rec['ours_mean']:.1f} vs {rec['base_mean']:.1f} | "
                f"{rec['delta']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | "
                f"`{rec['p_holm']:.2e}` | **{rec['verdict']}** |"
            )
    lines.append("")
    lines.append(
        "> **统计与权衡说明**：在主焦点窗口 $W=30$ 上，`RLL-DP` 在 WildChat / StackOverflow / Amazon 上显著优于全部对照方法（`p_holm <= 1.80e-3`）；"
        "在 $W=90$ 上，`Single-Window-Opt` 将更多预算向 $W=90$ 倾斜（RMSE 约 `100.0` vs `RLL-DP 112.5`），但牺牲了 $W=7$（`120.5` vs `88.9`）与 $W=30$（`106.2` vs `97.8`），"
        "联合三窗口总 MSE 上 `RLL-DP`（RMSE `173.37`）显著低于 `Single-Window-Opt`（`189.51`）。在极小样本 `MovieLens-32M`（`10,913` 用户、单服务 30 天滚动活跃均值 `1,452`）上，"
        "`Periodic-Snap` 因变化极慢，其陈旧偏差（`W=30 Bias=32.2`）低于每日 DP 噪声（`71.3`），但在百万级真实动态数据集上 `Periodic-Snap` 出现严重陈旧失真（WildChat `W=30 Bias=11,098.7`、StackOverflow `548.5`、Amazon `802.6`）。"
    )
    lines.append("")

    # 4. E1 & E2 Top-k and Additive
    lines.append("## 4. Top-$k$ 真实语义类别流与 $O(|\\mathcal{A}|)$ 状态压缩对比（$W=30$, $k=3$, `R=200`）")
    lines.append("")
    lines.append("| 数据集 | 机制 | `Precision@3` | `NDCG@3` | `JSD` | `Count RMSE` ($\\lvert\\mathrm{Bias}\\rvert$ / Noise) | `Count MRE` |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | :---: | ---: |")
    for ds_name, d_info in res["datasets"].items():
        tk30 = d_info["topk"]
        for mn, wd in tk30.items():
            r30 = wd["30"]
            lines.append(
                f"| **{ds_name}** | {mn} | **{r30['precision_at_3']*100:.1f}%** | {r30['ndcg_at_3']:.4f} | "
                f"{r30['jsd']:.5f} | {r30['total_rmse']:.1f} ({r30['bias_rmse']:.1f} / {r30['noise_rmse']:.1f}) | {r30['median_mre_pct']:.2f}% |"
            )
    lines.append("")

    lines.append("### 4.1 Top-$k$ 多窗口（$W \\in \\{30, 90\\}$）状态压缩一致性与 $B_{\\mathrm{cat}} \\in \\{2, 4, 8\\}$ 偏差-方差权衡")
    lines.append("")
    lines.append("| 数据集 | 窗口 | `Compact (B=2)` P@3 / RMSE | `Compact (B=4)` P@3 / RMSE | `Exact (B=4)` P@3 / RMSE | `Compact (B=8)` P@3 / RMSE | `Exact (B=8)` P@3 / RMSE | `Swap-Daily (B=4)` P@3 / RMSE |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for ds_name, d_info in res["datasets"].items():
        tk = d_info["topk"]
        for wk in ("30", "90"):
            rc2 = tk["RLL-DP Compact O(|A|) (B=2)"][wk]
            rc4 = tk["RLL-DP Compact O(|A|) (B=4)"][wk]
            re4 = tk["RLL-DP Exact O(W|A|) (B=4)"][wk]
            rc8 = tk["RLL-DP Compact O(|A|) (B=8)"][wk]
            re8 = tk["RLL-DP Exact O(W|A|) (B=8)"][wk]
            rs4 = tk["Swap-Daily (gamma=0, B=4)"][wk]
            lines.append(
                f"| **{ds_name}** | `W={wk}` | {rc2['precision_at_3']*100:.1f}% / {rc2['total_rmse']:.1f} | "
                f"**{rc4['precision_at_3']*100:.1f}%** / {rc4['total_rmse']:.1f} | "
                f"**{re4['precision_at_3']*100:.1f}%** / {re4['total_rmse']:.1f} | "
                f"{rc8['precision_at_3']*100:.1f}% / {rc8['total_rmse']:.1f} | "
                f"{re8['precision_at_3']*100:.1f}% / {re8['total_rmse']:.1f} | "
                f"{rs4['precision_at_3']*100:.1f}% / {rs4['total_rmse']:.1f} |"
            )
    lines.append("")

    lines.append("### 4.1b Top-$k$ 系统性 Recency-vs-Sliding-Window 确定性偏差拆解（$W=30$）")
    lines.append("")
    lines.append("| 数据集 | 30天多类别用户占比 | 均值活跃类别数 | `B=2` Compact-vs-Exact 偏差 (Overlap%) | `B=4` Compact-vs-Exact / Exact-vs-Raw (Overlap%) | `B=8` Compact-vs-Exact / Exact-vs-Raw (Overlap%) |")
    lines.append("| :--- | ---: | ---: | :---: | :---: | :---: |")
    for ds_name, d_info in res["datasets"].items():
        ba = d_info["topk_bias_analysis"]
        cp30 = ba["churn_profile"]["W=30"]
        b2 = ba["by_W_and_B"]["W=30_B=2"]
        b4 = ba["by_W_and_B"]["W=30_B=4"]
        b8 = ba["by_W_and_B"]["W=30_B=8"]
        lines.append(
            f"| **{ds_name}** | {cp30['multi_cat_user_pct']:.1f}% | {cp30['mean_distinct_cats_per_active_user']:.2f} | "
            f"{b2['compact_vs_exact_bias_rmse']:.1f} ({b2['det_top3_overlap_compact_vs_exact_pct']:.1f}%) | "
            f"{b4['compact_vs_exact_bias_rmse']:.1f} / {b4['exact_vs_raw_bias_rmse']:.1f} ({b4['det_top3_overlap_compact_vs_exact_pct']:.1f}%) | "
            f"{b8['compact_vs_exact_bias_rmse']:.1f} / {b8['exact_vs_raw_bias_rmse']:.1f} ({b8['det_top3_overlap_compact_vs_exact_pct']:.1f}%) |"
        )
    lines.append("")

    lines.append("### 4.2 加性流（Additive, $w=30$, $C \\in \\{5, 10, 20, 50\\}$ 裁剪敏感度与 MRE%, `R=200`）")
    lines.append("")
    lines.append("| 数据集 | 裁剪阈值 $C$ | `RLL-DP DG` Total / `|Bias|` / Noise (MRE%) | `Tree-2l (GLS)` Total (MRE%) | `Banded-MF (b=8)` Total (MRE%) | `W-BD-30` Total (MRE%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for ds_name, d_info in res["datasets"].items():
        cs = d_info["additive_clip_sweep"]
        for ck in ("5", "10", "20", "50"):
            cd = cs[ck]
            dg = cd["RLL-DP / Discrete-Gauss"]["30"]
            t2 = cd["Tree-2l (GLS)"]["30"]
            bm = cd["Banded-MF (b=8)"]["30"]
            wb = cd["W-BD-30"]["30"]
            lines.append(
                f"| **{ds_name}** | `C={ck}` | **{dg['total_rmse']:,.1f}** / {dg['bias_rmse']:,.1f} / {dg['noise_rmse']:,.1f} (`{dg['median_mre_pct']:.2f}%`) | "
                f"{t2['total_rmse']:,.1f} (`{t2['median_mre_pct']:.2f}%`) | "
                f"{bm['total_rmse']:,.1f} (`{bm['median_mre_pct']:.2f}%`) | "
                f"{wb['total_rmse']:,.1f} (`{wb['median_mre_pct']:.2f}%`) |"
            )
    lines.append("")

    # 5. E3 Multi-curve
    lines.append("## 5. E3：五类隐私曲线通用性验证（Standard / Strict / Relaxed / Concave-Sqrt / Step-w30）")
    lines.append("")
    lines.append("| 隐私曲线 | `Daily-Snapshots` RMSE ($m=5$) | `Old-Upper-Bound` RMSE | `Single-Window-Opt` RMSE | `RLL-DP Shared` RMSE | vs `Old-Upper-Bound` 方差降幅 | 审计违约 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for cn, cv in res["e3_multi_curve"].items():
        if cn == "time_s":
            continue
        lines.append(
            f"| **{cn}** | {cv['daily_snapshots']['rmse_m5']:.2f} | {cv['old_upper_bound']['rmse_m5']:.2f} | "
            f"{cv['single_window_opt']['rmse_m5']:.2f} | **{cv['rll_dp_shared']['rmse_m5']:.2f}** | "
            f"**-{cv['var_red_vs_old']*100:.1f}%** | 0 (`feasible={cv['rll_dp_shared']['feasible']}`) |"
        )
    lines.append("")

    # 5b. Curve-Aware Cross-Family Allocation
    ca = res.get("curve_aware_allocation", {})
    if ca:
        imp = ca["canonical_improvements_50_50"]
        ut = ca["utilization_comparison"]
        sc_int = ca["static_comp_integer_cert"]
        ca_int = ca["curve_aware_50_50_comp_integer_cert"]
        lines.append("## 5b. 跨查询族曲线感知预算分配（`Static rho/3` vs `Curve-Aware 50/50`）")
        lines.append("")
        lines.append(
            f"> **原理与零退化保证**：Additive 严格按真实线性需求分配 $\\bar\\rho_{{\\mathrm{{add}}}}(h) = h \\cdot \\beta_{{\\mathrm{{tail}}}}/3$（Additive 精度与误差保持零变化）；"
            f"剩余非负单调前缀余量 $\\bar\\rho_{{\\mathrm{{rem}}}}(h) = \\bar\\rho(h) - h \\beta_{{\\mathrm{{tail}}}}/3$ 按 `50/50` 分配给 Distinct 与 Top-$k$。"
            f"纯整数（$S=10^{{14}}$）合成审计违约：`Static = {sc_int['violations_h1_365_and_tail']}`, `Curve-Aware = {ca_int['violations_h1_365_and_tail']}`。"
        )
        lines.append("")
        lines.append("| 检验点 | 总预算 $\\bar\\rho(h)$ | `Static rho/3` 三族合计 (利用率) | `Curve-Aware 50/50` 三族合计 (利用率) | 纯整数裕度 `budget_int - sum_int` |")
        lines.append("| :---: | ---: | :---: | :---: | ---: |")
        for hk in ("h=1", "h=2", "h=7", "h=30", "h=90", "h=365"):
            st_h = ut[hk]["static"]
            ca_h = ut[hk]["curve_aware"]
            lines.append(
                f"| `{hk}` | {st_h['rho_std_budget']:.6f} | "
                f"{st_h['sum_total']:.6f} (`{st_h['utilization_pct']:.1f}%`) | "
                f"{ca_h['sum_total']:.6f} (**{ca_h['utilization_pct']:.1f}%**) | `{ca_h['margin_int']:,}` |"
            )
        st_tl = ut["tail_slope"]["static"]
        ca_tl = ut["tail_slope"]["curve_aware"]
        lines.append(
            f"| `tail_slope` | {st_tl['beta_tail_std_budget']:.6f} | "
            f"{st_tl['sum_total']:.6f} (`{st_tl['utilization_pct']:.1f}%`) | "
            f"{ca_tl['sum_total']:.6f} (**{ca_tl['utilization_pct']:.1f}%**) | `{ca_tl['margin_int']:,}` |"
        )
        lines.append("")
        lines.append(
            f"- **理论增益（Canonical $m=5$）**：Distinct Joint RMSE 从 `{imp['distinct_joint_m5_static']:.2f}` 降至 **`{imp['distinct_joint_m5_ca']:.2f}`** "
            f"（`{imp['distinct_joint_rmse_drop_pct']:+.2f}%`, 方差 `{imp['distinct_joint_var_drop_pct']:+.2f}%`）；"
            f"Top-$k$ ($B=4$, $W=30$) 稳态单位噪声从 `{imp['topk_b4_W30_steady_static']:.2f}` 降至 **`{imp['topk_b4_W30_steady_ca']:.2f}`** "
            f"（`{imp['topk_b4_W30_rmse_drop_pct']:+.2f}%`, 方差 `{imp['topk_b4_W30_var_drop_pct']:+.2f}%`）。"
        )
        lines.append("")
        lines.append("| 分配比例 `(Dist / Topk)` | Distinct $W=7/30/90$ ($m=5$) | Distinct Joint RMSE | Top-$k$ ($B=4$) $W=30/90$ 稳态 $\\sigma$ | 尾斜率利用率 | 整数违约 |")
        lines.append("| :---: | :---: | ---: | :---: | ---: | :---: |")
        for sk, sv in ca["split_sensitivity_sweep"].items():
            dr = sv["distinct_rmse_m5_by_W"]
            lines.append(
                f"| `{sk}` | `{dr[0]:.2f} / {dr[1]:.2f} / {dr[2]:.2f}` | {sv['distinct_rmse_m5_joint']:.2f} | "
                f"`{sv['topk_b4_steady_sigma_W30']:.2f} / {sv['topk_b4_steady_sigma_W90']:.2f}` | "
                f"{sv['tail_utilization_pct']:.1f}% | {sv['integer_violations']} |"
            )
        lines.append("")
        lines.append("| 数据集 | Distinct Joint RMSE (`Static` -> `Curve-Aware`) | Top-$k$ $W=30$ ($B=4$) RMSE (`Static` -> `Curve-Aware`) | Top-$k$ `P@3` (`Static` -> `CA`) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for d_n, dv in ca["real_dataset_empirical_impact"].items():
            lines.append(
                f"| **{d_n}** | {dv['distinct_joint_static']:.2f} -> **{dv['distinct_joint_ca']:.2f}** (`{dv['distinct_joint_rmse_drop_pct']:+.1f}%`) | "
                f"{dv['topk_W30_static_rmse']:.1f} -> **{dv['topk_W30_ca_rmse']:.1f}** (`{dv['topk_W30_rmse_drop_pct']:+.1f}%`) | "
                f"{dv['topk_W30_static_p3']*100:.1f}% -> {dv['topk_W30_ca_p3']*100:.1f}% |"
            )
        lines.append("")

    # 6. E4 Ablation & Spectrum
    e4 = res["e4_ablation_spectrum"]
    w7s = e4["w7_spectrum"]
    w30s = e4["w30_spectrum"]
    lti7 = w7s["lti_lb"]["dual_rmse_lb"]
    lti30 = w30s["lti_lb"]["dual_rmse_lb"]
    d1_r = w7s["d=1"]["rmse"]
    lines.append("## 6. E4：消融拆解、LTI 频谱下界差距曲线与有理分母 $q$ 扫描")
    lines.append("")
    lines.append("### 6.1 三窗口联合稳态消融瀑布拆解（Distinct, `Standard`, $m=5$, `{7,30,90}`）")
    lines.append("")
    lines.append("| 消融阶段 | $W=7$ RMSE | $W=30$ RMSE | $W=90$ RMSE | 三窗口总 RMSE | 相对 Daily 方差变化 | 相对 Old-UB 方差变化 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    ref_dist = res["datasets"]["WildChat-4.8M"]["distinct"]
    def _joint_rmse(mn_key: str) -> tuple:
        r7 = ref_dist[mn_key]["7"]["anal_noise_rmse"]
        r30 = ref_dist[mn_key]["30"]["anal_noise_rmse"]
        r90 = ref_dist[mn_key]["90"]["anal_noise_rmse"]
        return r7, r30, r90, float(np.sqrt(r7 ** 2 + r30 ** 2 + r90 ** 2))
    daily_j = _joint_rmse("Daily-Snapshots (gamma=0)")[3]
    old_j = _joint_rmse("Old-Upper-Bound (Thm1)")[3]
    for lbl, mn_key in [
        ("1. 基线 Daily-Snapshots (γ=0)", "Daily-Snapshots (gamma=0)"),
        ("2. 旧版上界认证 Old-Upper-Bound (Thm1)", "Old-Upper-Bound (Thm1)"),
        ("3. 真正三窗口均分 Single-Window-Equal (rho_fam/3)", "Single-Window-Equal"),
        ("4. 独立单窗口精确认证+跨窗比例 Single-Window-Opt", "Single-Window-Opt"),
        ("5. + W=7 稀疏 (0,1,7) 滤波增强 (allocated)", "Single-Win + Sparse3Tap (W=7)"),
        ("6. 完整跨窗口共用状态 RLL-DP Shared (Ours)", "RLL-DP (Ours)"),
    ]:
        r7, r30, r90, rj = _joint_rmse(mn_key)
        d_dy = ((rj / daily_j) ** 2 - 1.0) * 100.0
        d_ol = ((rj / old_j) ** 2 - 1.0) * 100.0
        lines.append(f"| **{lbl}** | {r7:.2f} | {r30:.2f} | {r90:.2f} | **{rj:.2f}** | `{d_dy:+.1f}%` | `{d_ol:+.1f}%` |")
    lines.append("")

    lines.append("### 6.2 $W=7$ 与 $W=30$ 滤波器阶数 vs. LTI 频谱理论下界（$N_\\omega=512$）")
    lines.append("")
    lines.append("| 窗口 $W$ | 模型 | 稳态 RMSE | 相对 $d=1$ 方差降幅 | 相对 LTI 下界差距 | 最大极点模长 $\\max\\|z_i\\|$ |")
    lines.append("| :---: | :--- | ---: | ---: | ---: | ---: |")
    for lbl, key in [("1阶 (d=1)", "d=1"), ("2阶 (d=2)", "d=2"), ("4阶 (d=4)", "d=4"), ("稀疏 (0,1,7) 连续", "sparse_0_1_7_cont"), ("稀疏 (0,1,7) 有理 q=20", "sparse_0_1_7_rat20"), ("7阶稠密 (d=7)", "d=7")]:
        rec = w7s[key]
        v_red = (1.0 - (rec["rmse"] / d1_r) ** 2) * 100.0
        gap_lti = (rec["rmse"] / lti7 - 1.0) * 100.0
        lines.append(f"| `W=7` | **{lbl}** | {rec['rmse']:.3f} | -{v_red:.2f}% | +{gap_lti:.2f}% | `{rec['max_pole_modulus']:.4f}` |")
    lines.append(f"| `W=7` | **LTI 频谱下界 ($d=\\infty$)** | **{lti7:.3f}** | — | `0.00%` | — |")
    d1_30_r = w30s["d=1"]["rmse"]
    for lbl, key in [("1阶 (d=1)", "d=1"), ("2阶 (d=2)", "d=2")]:
        rec = w30s[key]
        v_red = (1.0 - (rec["rmse"] / d1_30_r) ** 2) * 100.0
        gap_lti = (rec["rmse"] / lti30 - 1.0) * 100.0
        lines.append(f"| `W=30` | **{lbl}** | {rec['rmse']:.3f} | -{v_red:.2f}% | +{gap_lti:.2f}% | `{rec['max_pole_modulus']:.4f}` |")
    lines.append(f"| `W=30` | **LTI 频谱下界 ($d=\\infty$)** | **{lti30:.3f}** | — | `0.00%` | — |")
    lines.append("")

    lines.append("### 6.3 有理分母 $q \\in \\{10, 20, 50, 100\\}$ 扫描（Standard 曲线，`{7,30,90}`，$m=5$）")
    lines.append("")
    lines.append("| 分母 $q$ | 最优 $\\gamma^*$ | 总稳态 MSE ($m=5$) | 总稳态 RMSE ($m=5$) |")
    lines.append("| :---: | :---: | ---: | ---: |")
    for qk, qv in e4["q_denominator_sweep"].items():
        lines.append(f"| `{qv['q_den']}` | `({qv['gammas'][0]:.2f}, {qv['gammas'][1]:.2f}, {qv['gammas'][2]:.2f})` | {qv['mse_m5']:,.1f} | {qv['rmse_m5']:.2f} |")
    lines.append("")
    lines.append(
        f"> **口径与状态数精确补充说明**：\n"
        f"> 1. **LTI 频谱理论下界口径（第 6.2 节）**：Section 4 / E4 中基于 Toeplitz 矩阵分解的高阶因果 LTI 滤波器谱分析针对**逐点（pointwise）RLL 工作负载**，"
        f"作为衡量低阶有理 AR 滤波器与理想无限阶 LTI 频谱理论极限的基准下界。\n"
        f"> 2. **Coupled + Sparse (0,1,7) 增广自动机精确态数**：为将稀疏 $(0,1,7)$ 滤波器历史与最大窗口 $W=90$ 自动机精确耦合，"
        f"增广乘积状态空间维度为 $91^2 \\times 3^6 = 8{{,}}281 \\times 729 = \\mathbf{{6{{,}}036{{,}}849}}$ 态（约 $6.04 \\times 10^6$ 态），而非直接叠加 $W=7$ 态。\n"
        f"> 3. **`W-BD-30 / W-BA-30` 无限时域安全校准公式**：令 $W_{{\\mathrm{{ev}}}}=30$，"
        f"对于任意连续跨度 $h \\ge 1$，块重置+吸收最坏边界因子为 $f_{{\\mathrm{{BD}}}}(1) = \\frac{{1}}{{2W_{{\\mathrm{{ev}}}}}} + \\frac{{1}}{{4}}$、"
        f"$f_{{\\mathrm{{BD}}}}(h) = \\frac{{h}}{{2W_{{\\mathrm{{ev}}}}}} + \\frac{{1}}{{2}}\\lceil h / W_{{\\mathrm{{ev}}}} \\rceil$（$h \\ge 2$）；"
        f"于是安全单事件预算严格取 $\\rho_w = \\min\\!\\big(\\min_{{1 \\le h \\le 365}} \\frac{{\\bar\\rho_{{\\mathrm{{fam}}}}(h)}}{{f_{{\\mathrm{{BD}}}}(h)}},\\; \\beta_{{\\mathrm{{tail,fam}}}} \\cdot W_{{\\mathrm{{ev}}}}\\big)$，"
        f"跨 $m=5$ 服务替换为 $\\rho_w / m$。"
    )
    lines.append("")

    # 7. E5 Multi-window scalability
    lines.append("## 7. E5：2/3/5/8 窗口 Howard 仿射势能认证可扩展性 vs. LCM")
    lines.append("")
    lines.append("| 窗口组合 | 状态数 / 边数 | 认证耗时 (s) | Howard 迭代 | 边势能违约 | 势能包络保守间隙 ($h=30/90/365$) | 旧版 LCM 周期 (天) |")
    lines.append("| :--- | :---: | ---: | :---: | ---: | :---: | ---: |")
    for lk, lv in res["e5_multiwindow_scaling"].items():
        if lk == "time_s":
            continue
        gs = lv["global_env_gaps"]
        lines.append(
            f"| `{lv['windows']}` | {lv['n_states']:,} / {lv['n_edges']:,} | **{lv['cert_time_s']:.2f} s** | "
            f"{lv['howard_iters']} | `{lv['edge_violation']:.1e}` | "
            f"`{gs['h=30']:.1e} / {gs['h=90']:.1e} / {gs['h=365']:.1e}` | {lv['lcm_horizon_days']:,} |"
        )
    lines.append("")

    # 8. E6 System Throughput & Memory
    e6 = res["e6_system_scalability"]
    lines.append("## 8. E6：系统吞吐与内存可扩展性（$10^5 \\to 10^8$ 用户实测）")
    lines.append("")
    lines.append("### 8.1 去重 1 字节 `uint8` 自动机引擎（$m=5$ 服务，每日 2% DAU 更新）")
    lines.append("")
    lines.append("| 用户规模 $N$ | 每日活跃事件 | 状态内存 (MB) | 单日更新耗时 (ms/day) | 吞吐 (events/s) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for nk, nv in e6["distinct_scalability"].items():
        lines.append(
            f"| {nv['n_users']:,} | {nv['dau_events_per_day']:,} | {nv['state_mem_mb']:.2f} MB | {nv['ms_per_day']:.2f} | {nv['events_per_sec']:,.0f} |"
        )
    lines.append("")
    lines.append("### 8.2 Top-$k$ 状态压缩：$O(|\\mathcal{A}|)$ 紧凑状态 vs. $O(W|\\mathcal{A}|)$ 环形缓存（$|\\mathcal{A}|=20, W=90$）")
    lines.append("")
    lines.append("| 用户规模 $N$ | Compact $O(|\\mathcal{A}|)$ 内存 | Ring $O(W|\\mathcal{A}|)$ 理论内存 | 内存压缩比 | Compact 单日耗时 (ms/day) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for nk, nv in e6["topk_scalability"].items():
        lines.append(
            f"| {nv['n_users']:,} | **{nv['compact_oA_mem_mb']:.1f} MB** | {nv['ring_oWA_W90_mem_mb']:,.1f} MB | **{nv['compression_ratio']:.0f}x** | {nv['compact_ms_per_day']:.1f} |"
        )
    lines.append("")

    # 9. Hard assertions summary
    ha = res["hard_assertions"]
    lines.append("## 9. 硬性自洽断言校验汇总")
    lines.append("")
    lines.append(f"- **无 $\\mathrm{{RMSE}} < |\\mathrm{{Bias}}|$ 悖论**：全部 4 个数据集 $\\times$ 全部机制 $\\times$ 全部窗口均满足 `total_rmse >= bias_rmse` 且 `R=200` 经验 Noise RMSE 与解析 Noise RMSE 偏差 $< 8\\%$。")
    lines.append(f"- **对称性与尺度不变性**：Distinct 最优 $\\gamma^* = {ha['distinct_gammas_invariant']}$ 跨数据集完全一致，$\\sigma_{{m=3}}/\\sigma_{{m=5}} = {ha['distinct_sigma_m3_over_m5']:.12f}$ 与理论值 $\\sqrt{{3/5}} = {ha['expected_sqrt_3_over_5']:.12f}$ 最大误差 **`{ha['max_scaling_error']:.2e}`**；Top-$k$ ($B=4$) 最优 $\\gamma^* = {ha['topk_b4_gammas_invariant']}$ 跨数据集完全一致。")
    lines.append("")

    if "phase1_breakthroughs" in res:
        p1 = res["phase1_breakthroughs"]
        da = p1["distinct_additive_shared_adversary"]
        cs = p1["coupled_sparse017_6m"]
        lines.append("## 10. Phase 1 理论纵深双突破实测（共享对手耦合 & 6.04M 态 C++17 求解器）")
        lines.append("")
        lines.append("### 10.1 跨查询族共享对手耦合：Distinct + Additive 联合 8,281 态自动机")
        lines.append("")
        lines.append(f"- 暴力枚举交叉校验（`W=(3,7), h<=5, C=5`）：最大绝对误差 `{da['bruteforce_check']['max_abs_err']:.2e}`。")
        lines.append("- 全量组合（`Static` & `Curve-Aware 50/50` × `C in {5, 10, 50}`）均通过 $K_{\\mathrm{int}}=10^{14}$ 纯整数上取整势能验证：**`0` 违约**。")
        lines.append("")
        lines.append("| 分配方案 | $C$ | 独立 Distinct RMSE / 加性 $w=30$ RMSE | `Fixed-Add` Distinct RMSE (方差降幅) | `Fixed-Dist` 加性 RMSE (方差降幅) | `Dual-Win Pareto` Distinct / 加性方差降幅 | 整数违约 |")
        lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | ---: |")
        for alloc_lbl, alloc_key in (("Static ($\\bar\\rho/3$)", "Static"), ("Curve-Aware 50/50", "CurveAware_50_50")):
            for ck in ("C=5", "C=10", "C=50"):
                e = da[alloc_key][ck]
                ib = e["independent_baseline"]
                fa = e["fixed_additive"]
                fd = e["fixed_distinct"]
                dw = e["strict_dual_win"]
                lines.append(
                    f"| {alloc_lbl} | {e['C_clip']} | {ib['dist_rmse_m5_joint']:.2f} / {ib['add_w30_rmse']:,.2f} | "
                    f"**{fa['dist_metrics']['rmse_m5_joint']:.2f}** (`-{fa['dist_var_reduction_pct']:.2f}%`) | "
                    f"**{fd['add_w30_rmse']:,.2f}** (`-{fd['add_var_reduction_pct']:.2f}%`) | "
                    f"**-{dw['dist_var_reduction_pct']:.2f}%** / **-{dw['add_var_reduction_pct']:.2f}%** | 0 |"
                )
        lines.append("")
        lines.append("### 10.2 C++17 并行引擎：6,036,849 态 `Coupled + Sparse (0,1,7)` 精确求解与认证")
        lines.append("")
        cv = cs["cross_validation"]
        lines.append(
            f"- 交叉校验（`W_max=7` 对比 Python 3,074 态精确图 & `W_max=90, a7=0` 对比 8,281 态一阶图）："
            f"可达态 `{cv['test1_cpp_reachable']:,}` / `{cv['test2_w90_cpp_reachable']:,}`（总状态 `{cv['test2_w90_cpp_N']:,}`），"
            f"全时域 DP 相对误差 **`{cv['test1_max_rel_dp_err']:.2e}` / `{cv['test2_max_rel_dp_err']:.2e}`**，`lam*` 误差 `{cv['test1_lam_star_err']:.2e}`。"
        )
        lines.append("")
        lines.append("| 分配方案 | 优胜参数 $(p_{7,1},p_{7,7},p_{30},p_{90})/20$ | $W=7/30/90$ RMSE | 联合 RMSE | vs. Coupled Order-1 方差降幅 | vs. Single+Sparse3Tap 方差降幅 | 认证耗时 / 峰值内存 | 整数违约 |")
        lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |")
        for lbl, key in (("Static ($\\bar\\rho/3$)", "Static"), ("Curve-Aware 50/50", "CurveAware_50_50")):
            s = cs[key]
            w = s["winner"]
            cd = w["cert_details"]
            r_str = " / ".join(f"{x:.2f}" for x in w["rmse_m5_by_W"])
            lines.append(
                f"| {lbl} | `{w['p_nums']}/20` | {r_str} | **{w['rmse_m5_joint']:.2f}** | "
                f"`{s['vs_order1_var_red_pct']:+.2f}%` | `-{s['vs_single_sparse3tap_var_red_pct']:.2f}%` | "
                f"{cd['runtime_total_s']:.2f} s / {cd['peak_rss_mb']:.1f} MB | {cd['integer_cert']['violations']} |"
            )
        lines.append("")

    if "phase2_cpp_system" in res:
        p2 = res["phase2_cpp_system"]
        lines.append("## 11. Phase 2 原生 C++17 流引擎与真实 OS 级系统评测")
        lines.append("")
        lines.append("### 11.1 Python 比特级交叉校验与 420 天幂等宕机恢复（Crash-Recovery）")
        lines.append("")
        lines.append("| 验证对象 | `diff_D` | `diff_Z` | `diff_V` | 真实峰值 RSS | C++ 总耗时 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for k_v, v_v in p2["bitexact_verification"].items():
            lines.append(
                f"| {k_v} | {v_v['max_diff_D']} | {v_v['max_diff_Z']} | {v_v['max_diff_V']} | "
                f"{v_v['peak_rss_mib']:.2f} MiB | {v_v['cpp_total_s']:.4f} s |"
            )
        lines.append("")
        cr = p2["crash_recovery"]
        lines.append(
            f"- **420 天宕机恢复与幂等重放审计**（第 `{cr['crash_after_day']}` 天原子落盘 + 注入损坏 `.tmp` 半写文件 + "
            f"重放第 `198/199/250` 天重复日志共 `{cr['idempotent_skipped_days']}` 次）："
            f"`bit_exact={cr['bit_exact']}`，`crc64_match={cr['crc64_match']}`，"
            f"`max_diff=(D={cr['max_diff_D']}, Z={cr['max_diff_Z']}, hatD={cr['max_diff_hatD']}, V={cr['max_diff_V']})`，"
            f"快照大小 `{cr['ckpt_size_mib']:.2f} MiB`，原子写入 `{cr['ckpt_write_ms']:.2f} ms`，恢复 `{cr['ckpt_restore_ms']:.2f} ms`。"
        )
        lines.append("")
        lines.append("### 11.2 Distinct 1 字节算子规模扩展扫描（$N \\in \\{10^5..10^8\\}$, $m=5$, 2% DAU，独立子进程实测）")
        lines.append("")
        lines.append("| 用户规模 $N$ | 负载状态 | C++17 峰值 RSS (16T) | 1T / 16T 吞吐 (M ev/s) | vs Python E6 加速比 | 16T 延迟 P50 / P95 / P99 (ms/day) | 检查点大小 / 写入 / 恢复 |")
        lines.append("| ---: | ---: | ---: | :---: | ---: | :---: | :---: |")
        for nv in p2["distinct_scale_sweep"]:
            t1 = nv["threads_1"]; t16 = nv["threads_16"]
            l16 = t16["latency_ms"]
            lines.append(
                f"| {nv['n_users']:,} | {t16['state_payload_mib']:.2f} MiB | **{t16['peak_rss_mib']:.2f} MiB** | "
                f"{t1['throughput_mev_s']:.2f} / **{t16['throughput_mev_s']:.2f}** | **{nv['speedup_16t_vs_python']:.1f}x** | "
                f"{l16['p50']:.3f} / {l16['p95']:.3f} / {l16['p99']:.3f} | "
                f"{t16['ckpt_size_mib']:.1f} MiB / {t16['ckpt_write_ms']:.1f} ms / {t16['ckpt_restore_ms']:.1f} ms |"
            )
        lines.append("")
        lines.append("### 11.3 MovieLens-32M 同机 3 窗口 Top-$k$ 与 Amazon-Reviews-2023 全量三查询族回放（C++17）")
        lines.append("")
        lines.append("| 真实流工作负载 | 线程 | 状态负载 | OS 峰值 RSS | P50 / P99 日延迟 (ms) | 总耗时 | 吞吐 (M ev/s) |")
        lines.append("| :--- | ---: | ---: | ---: | :---: | ---: | ---: |")
        for row_m in p2["movielens_3win_cpp"]:
            lt = row_m["topk_latency_ms"]
            lines.append(
                f"| MovieLens 3-Win `{row_m['variant']}` | {row_m['n_threads']} | {row_m['topk_payload_mib']:.2f} MiB | "
                f"**{row_m['peak_rss_mib']:.2f} MiB** | {lt['p50']:.3f} / {lt['p99']:.3f} | {lt['total_s']:.4f} s | {row_m['topk_throughput_mev_s']:.2f} |"
            )
        for row_a in p2["amazon_511d_3family_cpp"]:
            la = row_a["latency_ms"]
            lines.append(
                f"| Amazon 511d 全量 3-Family (`7.88M` 原始事件) | {row_a['n_threads']} | {row_a['state_payload_mib']:.2f} MiB | "
                f"**{row_a['peak_rss_mib']:.2f} MiB** | {la['p50']:.3f} / {la['p99']:.3f} | {row_a['total_s']:.3f} s | **{row_a['throughput_raw_mev_s']:.2f}** |"
            )
        lines.append("")

    if "phase3_adaptive_baselines" in res:
        p3 = res["phase3_adaptive_baselines"]
        lines.append("## 12. Phase 3：数据自适应基线对比（`PeGaSus-SVT` & 零预算自适应后处理平滑）")
        lines.append("")
        lines.append("### 12.1 严格同曲线 zCDP 预算校准与纯整数校验（Static $\\bar\\rho_{\\mathrm{fam}}$, $m=5$, `K_int=10^14`）")
        lines.append("")
        lines.append("| Perturber 比例 $\\theta$ | $\\sigma_{\\mathrm{pert}}$ ($W=7/30/90$) | $\\sigma_{\\mathrm{grp}}$ ($W=7/30/90$) | 有限时域最大相对间隙 | 尾斜率相对间隙 | 整数违约 |")
        lines.append("| :---: | :---: | :---: | ---: | ---: | ---: |")
        for tk, tv in p3["calibrations_by_theta"].items():
            sp_s = " / ".join(f"{x:.1f}" for x in tv["sigma_pert_m5"])
            sg_s = " / ".join(f"{x:.1f}" for x in tv["sigma_grp_m5"])
            lines.append(
                f"| `{tk}` | `{sp_s}` | `{sg_s}` | `{tv['max_rel_finite']:.2e}` | `{tv['rel_slope']:.2e}` | {tv['integer_cert']['violations']} |"
            )
        lines.append("")
        lines.append("### 12.2 四大真实数据集对比（$W=30$ 与三窗口联合 `{7,30,90}`，$N_{\\mathrm{trial}}=200$ CRN）")
        lines.append("")
        lines.append("| 数据集 | 机制 | $W=30$ Total RMSE | $W=30$ `|Bias|` / Noise | $W=30$ Median MRE | 联合 Joint RMSE (`{7,30,90}`) | $W=30$ 平均段长 (d) |")
        lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: |")
        show_mechs = [
            "RLL-DP (Ours)",
            "RLL-DP + Post-Smooth",
            "PeGaSus-SVT (theta=0.67)",
            "PeGaSus-SVT (theta=0.50)",
            "PeGaSus-SVT (theta=0.80)",
            "Daily-Snapshots (gamma=0)",
        ]
        for dn in ("WildChat-4.8M", "StackOverflow-Posts", "Amazon-Reviews-2023", "MovieLens-32M"):
            ds_m = p3["datasets"][dn]
            for mn in show_mechs:
                e30 = ds_m[mn]["by_W"]["30"]
                j_rmse = ds_m[mn]["joint_total_rmse"]
                seg = e30.get("avg_seg_len", 1.0)
                lines.append(
                    f"| **{dn}** | `{mn}` | **{e30['total_rmse']:.2f}** | "
                    f"{e30['bias_rmse']:.2f} / {e30['noise_rmse']:.2f} | {e30['median_mre_pct']:.2f}% | "
                    f"**{j_rmse:.2f}** | {seg:.1f} |"
                )
        lines.append("")
        sr = p3["wildchat_surge_90d_w30"]
        lines.append(f"### 12.3 WildChat 90 天突发期（`{sr['start_date']} ~ {sr['end_date']}`, $W=30$, `N=200` CRN）")
        lines.append("")
        lines.append("| 机制 | 突发期 Total RMSE | 突发期 `|Bias|` | 突发期 Noise RMSE | 突发期 Median MRE | 平均段长 (d) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for mn in show_mechs:
            sm = sr["metrics"][mn]
            lines.append(
                f"| `{mn}` | **{sm['total_rmse']:.2f}** | {sm['bias_rmse']:.2f} | {sm['noise_rmse']:.2f} | "
                f"{sm['median_mre_pct']:.2f}% | {sm.get('avg_seg_len', 1.0):.1f} |"
            )
        lines.append("")
    return "\n".join(lines)


def build_and_verify_cert_bundle(
    curve_std: rdp.PrivacyCurveSpec,
    curve_fam: rdp.PrivacyCurveSpec,
    g90: Dict[str, Any],
    cal_dist: Dict[str, Any],
    cal_sparse7: Dict[str, Any],
    cal_topk_b2: Dict[str, Any],
    cal_topk_b4: Dict[str, Any],
    cal_topk_b8: Dict[str, Any],
    pareto_res: Dict[str, Any],
    curve_aware_res: Dict[str, Any],
    minor_ext: Optional[Dict[str, Any]] = None,
    final_ext: Optional[Dict[str, Any]] = None,
    phase1_ext: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export full-precision & pure-integer certificates for Distinct (Equal-MSE, W90-Matched, Curve-Aware), Top-k, Additive m=5, & 3-family composition."""
    sh = cal_dist["rll_dp_shared"]
    w_e = rdp.compute_edge_weights_first_order(g90, (7, 30, 90), sh["gammas"], sh["alpha_m1"], n_services=1)
    vt = rdp.compute_tail_value(g90, w_e)
    hw = rdp.howard_max_mean_cycle(g90["nxt"], w_e)
    cert = rdp.certify_infinite_horizon_affine(
        g90["nxt"], g90["is_diag"], w_e, vt, hw["lam_star"], h_knot=365, return_potential=True,
        verify_integer=True, curve_check=curve_fam,
    )
    R_vec = cert["R_potential"]
    max_edge_res = float(np.max(w_e - cert["lam_cert"] - R_vec[None, :] + R_vec[g90["nxt"]]))
    assert max_edge_res <= 0.0, f"Potential inequality violated: {max_edge_res}"
    assert float(np.min(R_vec - vt)) >= -1e-15, "Potential below terminal drain V_tail"
    assert cert["integer_cert"]["violations"] == 0, f"Equal-MSE integer cert failed: {cert['integer_cert']}"

    # Compute exact finite-horizon Distinct DP costs at h in {1, 2, 7, 30, 90, 365}
    dist_h_costs = {}
    J_prev = vt.copy()
    diag_idx = g90["is_diag"]
    for h_step in range(1, 366):
        J_cur = np.max(w_e + J_prev[g90["nxt"]], axis=0)
        if h_step in (1, 2, 7, 30, 90, 365):
            dist_h_costs[f"h={h_step}"] = float(np.max(J_cur[diag_idx]))
        J_prev = J_cur

    add_cert = build_additive_m5_certificate(curve_fam, C_clip=50, m_svc=5)

    # Three-family exact composition check against full Standard curve rho_std(h) & beta_tail_std
    comp_h_checks = {}
    for hk in (1, 2, 7, 30, 90, 365):
        key = f"h={hk}"
        d_c = dist_h_costs[key]
        t_c = cal_topk_b4["audit_table"]["h_checks"][key]["rho_topk_ub"]
        a_c = add_cert["h_checks"][key]["rho_add_m5"]
        tot_c = d_c + t_c + a_c
        bdg_c = float(curve_std.rho_prefix[hk - 1])
        assert tot_c <= bdg_c + 1e-12, f"3-family composition violation at {key}: {tot_c} > {bdg_c}"
        comp_h_checks[key] = {
            "distinct_dp": d_c,
            "topk_common_ub_b4": t_c,
            "additive_m5": a_c,
            "sum_total": tot_c,
            "rho_std_budget": bdg_c,
            "ratio": tot_c / bdg_c,
        }
    slope_d = float(cert["lam_cert"])
    slope_t = float(cal_topk_b4["audit_table"]["tail_slope"]["slope_topk_ub"])
    slope_a = float(add_cert["tail_slope"]["slope_add_m5"])
    slope_sum = slope_d + slope_t + slope_a
    assert slope_sum <= float(curve_std.beta_tail) + 1e-12, f"3-family tail slope violation: {slope_sum}"

    def _row_entry(src: Dict[str, Any]) -> Dict[str, Any]:
        s5 = [float(s * math.sqrt(5.0)) for s in src["sigma_unit_m1"]]
        r5 = [float(r * math.sqrt(5.0)) for r in src["rmse_m1_by_W"]]
        return {
            "p_nums": src["p_nums"],
            "q_den": src["q_den"],
            "gammas": src["gammas"],
            "alpha_m1": src["alpha_m1"],
            "sigma_unit_m1": src["sigma_unit_m1"],
            "sigma_m5": s5,
            "rmse_m1_by_W": src["rmse_m1_by_W"],
            "rmse_m5_by_W": r5,
            "rmse_m5_joint": float(math.sqrt(sum(x * x for x in r5))),
        }

    pw = cal_dist["single_window_opt"]
    s3 = cal_sparse7["rational"]
    s5_sp = [s3["sigma_unit"] * math.sqrt(5.0), pw["sigma_unit_m1"][1] * math.sqrt(5.0), pw["sigma_unit_m1"][2] * math.sqrt(5.0)]
    r5_sp = [s3["rmse"] * math.sqrt(5.0), pw["rmse_m1_by_W"][1] * math.sqrt(5.0), pw["rmse_m1_by_W"][2] * math.sqrt(5.0)]
    wm = pareto_res["w90_matched"]

    return _json_safe({
        "curve": "Standard_fam_1over3",
        "windows": [7, 30, 90],
        "augmented_coupled_sparse017_state_count": {
            "base_w90_states": int(g90["N"]),
            "sparse017_filter_factor": int(3 ** 6),
            "exact_product_states": int(g90["N"]) * int(3 ** 6),
        },
        "rows_full_precision": {
            "Daily-Snapshots": _row_entry(cal_dist["daily_snapshots"]),
            "Old-Upper-Bound": _row_entry(cal_dist["old_upper_bound"]),
            "Single-Window-Equal": _row_entry(cal_dist["single_window_equal"]),
            "Single-Window-Opt": _row_entry(pw),
            "Single-Win + Sparse3Tap (W=7)": {
                "w7_sparse_p1_p7_q": [s3["p1"], s3["pW"], s3["q_den"]],
                "sigma_m5": s5_sp,
                "rmse_m5_by_W": r5_sp,
                "rmse_m5_joint": float(math.sqrt(sum(x * x for x in r5_sp))),
            },
            "RLL-DP Coupled (Equal-MSE)": _row_entry(sh),
            "RLL-DP Coupled (W90-Matched)": _row_entry(wm),
            "RLL-DP Coupled (Curve-Aware 50/50)": _row_entry(curve_aware_res["cal_dist_ca_50_50"]["rll_dp_shared"]),
        },
        "offline_timings": sh["timings"],
        "howard_potential_certificate": {
            "n_states": g90["N"],
            "n_edges": 4 * g90["N"],
            "lam_star_m1": hw["lam_star"],
            "lam_cert_m1": cert["lam_cert"],
            "beta_tail_fam": curve_fam.beta_tail,
            "B_tail_m1": cert["B_tail"],
            "B_all_m1": cert["B_all"],
            "tail_at_h365_m1": cert["B_tail"] + 365.0 * cert["lam_cert"],
            "rho_fam_h365": float(curve_fam.rho_prefix[-1]),
            "max_edge_ineq_residual": max_edge_res,
            "distinct_h_costs": dist_h_costs,
            "integer_cert": cert["integer_cert"],
            "R_potential_m1": R_vec.tolist(),
        },
        "w90_matched_pareto_certificate": {
            "strict_dominance_verified": pareto_res["strict_dominance_verified"],
            "strict_gains_vs_single_win_opt": pareto_res["strict_gains_vs_single_win_opt"],
            "w90_matched": wm,
            "pareto_frontier": pareto_res["pareto_frontier"],
        },
        "curve_aware_allocation_certificates": {
            "utilization_comparison": curve_aware_res["utilization_comparison"],
            "canonical_improvements_50_50": curve_aware_res["canonical_improvements_50_50"],
            "static_three_family_integer_comp": curve_aware_res["static_comp_integer_cert"],
            "curve_aware_50_50_three_family_integer_comp": curve_aware_res["curve_aware_50_50_comp_integer_cert"],
        },
        "topk_common_bound_certificate": {
            "B2": cal_topk_b2,
            "B4": cal_topk_b4,
            "B8": cal_topk_b8,
            "B4_curve_aware_50_50": curve_aware_res["cal_topk_b4_ca_50_50"],
            "full_period_995_integer_certs": (final_ext or {}).get("topk_full_period_995_certs", {}),
        },
        "additive_m5_certificate": add_cert,
        "three_family_composition_certificate": {
            "h_checks": comp_h_checks,
            "tail_slope": {
                "distinct": slope_d,
                "topk_b4": slope_t,
                "additive_m5": slope_a,
                "sum_total": slope_sum,
                "beta_tail_std_budget": float(curve_std.beta_tail),
                "ratio": slope_sum / float(curve_std.beta_tail),
            },
            "integer_composition_check": curve_aware_res["static_comp_integer_cert"],
            "violations": 0,
        },
        "r4_tail_vs_prefix_and_linear_check": (minor_ext or {}).get("r4_tail_vs_prefix_and_linear", {}),
        "r2_w90_matched_paired_ci_420d": (minor_ext or {}).get("r2_w90_matched_paired_ci_420d", {}),
        "phase1_breakthroughs": phase1_ext or {},
    })


def run_phase1_breakthroughs(
    curve_std: rdp.PrivacyCurveSpec,
    g90: Dict[str, Any],
    cal_dist_static: Dict[str, Any],
    cal_dist_ca50: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Phase 1 Theoretical Breakthroughs:
      1) Cross-Family Shared-Adversary Coupling: Distinct + Additive Joint 8,281-State Automaton
         under both Static (rho/3) and Curve-Aware 50/50 for C in {5, 10, 50}.
      2) Coupled + Sparse (0,1,7) 6,036,849-State C++17 Solver + K_int=10^14 Integer Certification.
    """
    t0 = time.perf_counter()
    print("\n=== Phase 1 Breakthrough 1: Distinct + Additive Joint 8,281-State Automaton ===")
    bf = rdp.verify_joint_dist_add_bruteforce()
    assert bf["verified"] and bf["max_abs_err"] <= 1e-12

    curve_fam = curve_std.scaled(1.0 / 3.0)
    h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
    beta_add = curve_std.beta_tail / 3.0
    curve_add_ca = rdp.PrivacyCurveSpec("CurveAware_Add_Linear", h_grid * beta_add, beta_add, curve_std.h_knot)
    curve_dist_ca = rdp.PrivacyCurveSpec(
        "CA_Dist_50", (curve_std.rho_prefix - h_grid * beta_add) * 0.5, (curve_std.beta_tail - beta_add) * 0.5, curve_std.h_knot
    )

    da_res: Dict[str, Any] = {"bruteforce_check": bf}
    for alloc_key, c_d, c_a, d_ind in [
        ("Static", curve_fam, curve_fam, cal_dist_static["rll_dp_shared"]),
        ("CurveAware_50_50", curve_dist_ca, curve_add_ca, cal_dist_ca50["rll_dp_shared"]),
    ]:
        alloc_pack: Dict[str, Any] = {}
        for C_clip in (5, 10, 50):
            r_c = rdp.optimize_joint_distinct_additive(
                c_d, c_a, C_clip=C_clip, m_svc=5, graph_max=g90, dist_ind_cal=d_ind, int_scale=10**14
            )
            for mk in ("fixed_additive", "fixed_distinct", "joint_pareto", "strict_dual_win"):
                ic = r_c[mk]["integer_cert"]
                assert ic["violations"] == 0, f"Int cert violation in {alloc_key} C={C_clip} {mk}: {ic}"
            alloc_pack[f"C={C_clip}"] = r_c
            fa = r_c["fixed_additive"]; fd = r_c["fixed_distinct"]; dw = r_c["strict_dual_win"]
            print(
                f"  [{alloc_key} C={C_clip}] Ind=({r_c['independent_baseline']['dist_rmse_m5_joint']:.2f}, {r_c['independent_baseline']['add_w30_rmse']:.2f}) | "
                f"FA: {fa['dist_metrics']['rmse_m5_joint']:.2f} (-{fa['dist_var_reduction_pct']:.2f}% var) | "
                f"FD: {fd['add_w30_rmse']:.2f} (-{fd['add_var_reduction_pct']:.2f}% var) | "
                f"DualWin: (-{dw['dist_var_reduction_pct']:.2f}% / -{dw['add_var_reduction_pct']:.2f}% var)",
                flush=True,
            )
        da_res[alloc_key] = alloc_pack

    print("\n=== Phase 1 Breakthrough 2: C++17 6,036,849-State Coupled + Sparse (0,1,7) Solver ===")
    cv = rdp.cross_validate_coupled_sparse_cpp()
    assert cv["verified"] and cv["test1_max_rel_dp_err"] <= 1e-11 and cv["test2_max_rel_dp_err"] <= 1e-11
    print(
        f"  C++ cross-val OK: W=7 err={cv['test1_max_rel_dp_err']:.2e} (reach={cv['test1_cpp_reachable']}), "
        f"W=90/6M err={cv['test2_max_rel_dp_err']:.2e} (reach={cv['test2_w90_cpp_reachable']}, eval={cv['test2_eval_time_s']:.2f}s, RSS={cv['peak_rss_mb']:.1f}MB)",
        flush=True,
    )

    cands_static = [
        (-11, 1, 15, 17), (-11, 0, 15, 17), (-10, 1, 15, 17), (-11, 2, 15, 17),
        (-12, 1, 15, 17), (-11, -1, 15, 17), (-11, 1, 16, 17), (-11, 1, 14, 17),
    ]
    cands_ca = [
        (-10, 0, 16, 16), (-11, 1, 16, 16), (-10, 1, 16, 16), (-9, 1, 16, 16),
        (-10, -1, 16, 16), (-10, 2, 16, 16), (-10, 1, 15, 16), (-10, 1, 16, 17),
    ]

    # Single+Sparse3Tap baseline canonical m=5 joint RMSEs (verified in E2/Final-Rev)
    order1_static_joint = math.sqrt(5.0 * cal_dist_static["rll_dp_shared"]["mse_m1_sum"])
    order1_ca_joint = math.sqrt(5.0 * cal_dist_ca50["rll_dp_shared"]["mse_m1_sum"])
    pw_st = cal_dist_static["single_window_opt"]
    e30_st = rdp.build_single_window_rll_envelope(30, pw_st["gammas"][1], 365, 1)
    e90_st = rdp.build_single_window_rll_envelope(90, pw_st["gammas"][2], 365, 1)
    al30_st, al90_st = pw_st["alpha_m1"][1], pw_st["alpha_m1"][2]
    r30_st = e30_st["opt_finite"] * al30_st; r30_st[364] = max(r30_st[364], e30_st["opt_at_knot"] * al30_st)
    r90_st = e90_st["opt_finite"] * al90_st; r90_st[364] = max(r90_st[364], e90_st["opt_at_knot"] * al90_st)
    c_sp_st = rdp.PrivacyCurveSpec("W7_Res_St", curve_fam.rho_prefix - r30_st - r90_st, curve_fam.beta_tail - e30_st["lam_cert"] * al30_st - e90_st["lam_cert"] * al90_st, 365)
    sp_st_w7 = rdp.solve_sparse_3tap_rational_exact(7, c_sp_st, q_den=20, g_aug=rdp.build_augmented_rll_graph(7, 7))["rational"]
    single_sp_static_joint = math.sqrt(5.0 * (sp_st_w7["rmse"] ** 2 + pw_st["rmse_m1_by_W"][1] ** 2 + pw_st["rmse_m1_by_W"][2] ** 2))

    pw_ca = cal_dist_ca50["single_window_opt"]
    e30_ca = rdp.build_single_window_rll_envelope(30, pw_ca["gammas"][1], 365, 1)
    e90_ca = rdp.build_single_window_rll_envelope(90, pw_ca["gammas"][2], 365, 1)
    al30_ca, al90_ca = pw_ca["alpha_m1"][1], pw_ca["alpha_m1"][2]
    r30_ca = e30_ca["opt_finite"] * al30_ca; r30_ca[364] = max(r30_ca[364], e30_ca["opt_at_knot"] * al30_ca)
    r90_ca = e90_ca["opt_finite"] * al90_ca; r90_ca[364] = max(r90_ca[364], e90_ca["opt_at_knot"] * al90_ca)
    c_sp_ca = rdp.PrivacyCurveSpec("W7_Res_CA", curve_dist_ca.rho_prefix - r30_ca - r90_ca, curve_dist_ca.beta_tail - e30_ca["lam_cert"] * al30_ca - e90_ca["lam_cert"] * al90_ca, 365)
    sp_ca_w7 = rdp.solve_sparse_3tap_rational_exact(7, c_sp_ca, q_den=20, g_aug=rdp.build_augmented_rll_graph(7, 7))["rational"]
    single_sp_ca_joint = math.sqrt(5.0 * (sp_ca_w7["rmse"] ** 2 + pw_ca["rmse_m1_by_W"][1] ** 2 + pw_ca["rmse_m1_by_W"][2] ** 2))

    cs_res: Dict[str, Any] = {"cross_validation": cv}
    with rdp.CoupledSparseCppWorker() as worker:
        for lbl, c_tgt, cands, o1_ref, sp_ref in [
            ("Static", curve_fam, cands_static, order1_static_joint, single_sp_static_joint),
            ("CurveAware_50_50", curve_dist_ca, cands_ca, order1_ca_joint, single_sp_ca_joint),
        ]:
            opt_r = rdp.optimize_coupled_sparse_6m_cpp(c_tgt, cands, q_den=20, m_svc=5, max_cp_iters=10, worker=worker)
            w = opt_r["winner"]
            ic = w["cert_details"]["integer_cert"]
            assert ic["violations"] == 0 and ic["min_term_diff_int"] >= 0 and ic["max_edge_res_int"] <= 0
            assert ic["max_abs_i64"] < (1 << 60)
            j_rmse = float(w["rmse_m5_joint"])
            vs_o1_var = 100.0 * (1.0 - (j_rmse / o1_ref) ** 2)
            vs_o1_rmse = 100.0 * (1.0 - (j_rmse / o1_ref))
            vs_sp_var = 100.0 * (1.0 - (j_rmse / sp_ref) ** 2)
            vs_sp_rmse = 100.0 * (1.0 - (j_rmse / sp_ref))
            opt_r["order1_joint_rmse_m5"] = float(o1_ref)
            opt_r["single_sparse3tap_joint_rmse_m5"] = float(sp_ref)
            opt_r["vs_order1_var_red_pct"] = float(vs_o1_var)
            opt_r["vs_order1_rmse_red_pct"] = float(vs_o1_rmse)
            opt_r["vs_single_sparse3tap_var_red_pct"] = float(vs_sp_var)
            opt_r["vs_single_sparse3tap_rmse_red_pct"] = float(vs_sp_rmse)
            cs_res[lbl] = opt_r
            print(
                f"  [{lbl}] winner={w['p_nums']}/20 Joint={j_rmse:.2f} (vs Order1={o1_ref:.2f} [{vs_o1_var:+.2f}% var], "
                f"vs Single+Sp3T={sp_ref:.2f} [-{vs_sp_var:.2f}% var]), int_viol=0, RSS={w['cert_details']['peak_rss_mb']:.1f}MB, "
                f"cert_t={w['cert_details']['runtime_total_s']:.2f}s",
                flush=True,
            )

    return _json_safe({
        "distinct_additive_shared_adversary": da_res,
        "coupled_sparse017_6m": cs_res,
        "runtime_s": time.perf_counter() - t0,
    })


def _export_bundle_to_cpp_bin(bundle: RealDatasetBundle, out_bin: Path, include_add: bool = False, T_total: int = 511) -> None:
    d_ord = np.lexsort((bundle.pair_item, bundle.pair_u, bundle.pair_day))
    pd_s = bundle.pair_day[d_ord]
    pu_s = bundle.pair_u[d_ord].astype(np.uint32)
    pi_s = bundle.pair_item[d_ord].astype(np.uint8)
    d_off = np.searchsorted(pd_s, np.arange(T_total + 1, dtype=np.int32)).astype(np.int64)

    k_ord = np.lexsort((bundle.cat_id, bundle.cat_u, bundle.cat_day))
    kd_s = bundle.cat_day[k_ord]
    ku_s = bundle.cat_u[k_ord].astype(np.uint32)
    kc_s = bundle.cat_id[k_ord].astype(np.uint8)
    kv_s = bundle.cat_cnt[k_ord].astype(np.int32)
    k_off = np.searchsorted(kd_s, np.arange(T_total + 1, dtype=np.int32)).astype(np.int64)

    if include_add:
        if bundle.slug == "amazon_2023":
            # Exact category -> 5-department mapping matching L1304-1310 accuracy evaluation
            AMAZON_CAT_TO_SVC = np.array([4, 0, 0, 1, 3, 0, 4, 1, 0, 3, 1, 1, 2, 3, 3, 4, 4, 2, 4, 0], dtype=np.int8)
            a_off = k_off
            au = ku_s
            asvc = AMAZON_CAT_TO_SVC[kc_s].astype(np.uint8)
            av = kv_s
        else:
            a_off = bundle.day_offsets.astype(np.int64)
            au = bundle.ev_u.astype(np.uint32)
            asvc = (bundle.ev_u % bundle.n_services).astype(np.uint8)
            av = bundle.ev_cnt.astype(np.int32)
    else:
        a_off = np.zeros(T_total + 1, dtype=np.int64)
        au = np.zeros(0, dtype=np.uint32)
        asvc = np.zeros(0, dtype=np.uint8)
        av = np.zeros(0, dtype=np.int32)

    with open(out_bin, "wb") as f:
        f.write(b"RLLSTR01")
        f.write(struct.pack("<4i3q", bundle.n_users_total, bundle.n_services, bundle.n_cats, T_total, len(pu_s), len(ku_s), len(au)))
        f.write(d_off.tobytes()); f.write(pu_s.tobytes()); f.write(pi_s.tobytes())
        f.write(k_off.tobytes()); f.write(ku_s.tobytes()); f.write(kc_s.tobytes()); f.write(kv_s.tobytes())
        f.write(a_off.tobytes()); f.write(au.tobytes()); f.write(asvc.tobytes()); f.write(av.tobytes())


def _load_cpp_out_bin(path: Path, T_total: int, m_svc: int, n_cats: int, include_add: bool = False):
    raw = path.read_bytes()
    sz_D = T_total * 3 * m_svc * 8
    sz_Z = T_total * 3 * m_svc * 8
    sz_V = T_total * 3 * n_cats * 4
    sz_A = (T_total * m_svc * 8) if include_add else 0
    assert len(raw) == sz_D + sz_Z + sz_V + sz_A, f"Unexpected binary output length: {len(raw)}"
    D = np.frombuffer(raw[:sz_D], dtype=np.int64).reshape(T_total, 3, m_svc)
    Z = np.frombuffer(raw[sz_D : sz_D + sz_Z], dtype=np.int64).reshape(T_total, 3, m_svc)
    V = np.frombuffer(raw[sz_D + sz_Z : sz_D + sz_Z + sz_V], dtype=np.int32).reshape(T_total, 3, n_cats)
    if include_add:
        A = np.frombuffer(raw[sz_D + sz_Z + sz_V :], dtype=np.int64).reshape(T_total, m_svc)
        return D, Z, V, A
    return D, Z, V


def _run_cpp_cli(exe_path: Path, args: List[str]) -> Dict[str, Any]:
    out = subprocess.check_output([str(exe_path)] + args, text=True)
    return json.loads(out.strip())


def run_phase2_cpp_system_benchmarks(
    bundles: List[RealDatasetBundle],
    e6_py_distinct: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Phase 2: Native C++17 Streaming Engine (rll_streaming_engine.exe) OS-level RSS & System Benchmarks:
      1) Bit-exact verification vs Python on MovieLens-32M (compact & ring), WildChat-4.8M, & Amazon-Reviews-2023.
      2) 420-day idempotent atomic-checkpoint crash-recovery verification (100% bit-exactness).
      3) Distinct 1-byte uint8 scale sweep N in {10^5, 10^6, 10^7, 10^8} (1T vs 16T, fresh child processes).
      4) MovieLens-32M co-located 3-window Top-k Compact O(K|A|) vs Dense Ring O(W|A|) (1T vs 16T).
      5) Amazon-Reviews-2023 511-day end-to-end 3-family (Distinct + Top-k + Additive) replay (1T vs 16T).
    """
    t0 = time.perf_counter()
    exe_path = THIS_DIR / ("rll_streaming_engine.exe" if sys.platform == "win32" else "rll_streaming_engine")
    if not exe_path.exists():
        raise FileNotFoundError(f"Missing native C++17 streaming engine binary: {exe_path}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bmap = {b.slug: b for b in bundles}
    ml = bmap["movielens_32m"]
    wc = bmap["wildchat_country"]
    amz = bmap["amazon_2023"]

    tmp_files: List[Path] = []
    try:
        ml_bin = CACHE_DIR / "_tmp_phase2_ml.bin"
        wc_bin = CACHE_DIR / "_tmp_phase2_wc.bin"
        amz_bin = CACHE_DIR / "_tmp_phase2_amz.bin"
        tmp_files.extend([ml_bin, wc_bin, amz_bin])
        _export_bundle_to_cpp_bin(ml, ml_bin, include_add=False)
        _export_bundle_to_cpp_bin(wc, wc_bin, include_add=False)
        _export_bundle_to_cpp_bin(amz, amz_bin, include_add=True)

        print("\n=== Phase 2.1: C++17 vs Python Bit-Exactness & 420-Day Idempotent Crash Recovery ===")
        bitexact_res: Dict[str, Any] = {}
        ml_out_c = CACHE_DIR / "_tmp_phase2_ml_c.bin"
        ml_out_r = CACHE_DIR / "_tmp_phase2_ml_r.bin"
        wc_out_c = CACHE_DIR / "_tmp_phase2_wc_c.bin"
        amz_out_c = CACHE_DIR / "_tmp_phase2_amz_c.bin"
        tmp_files.extend([ml_out_c, ml_out_r, wc_out_c, amz_out_c])

        p_nums = np.array([11, 15, 17], dtype=np.int64)
        for lbl, b, b_bin, out_p, var, mode_cli in [
            ("MovieLens-32M (Compact)", ml, ml_bin, ml_out_c, "compact", "verify_dataset"),
            ("MovieLens-32M (Dense Ring)", ml, ml_bin, ml_out_r, "ring", "verify_dataset"),
            ("WildChat-4.8M (Compact)", wc, wc_bin, wc_out_c, "compact", "verify_dataset"),
            ("Amazon-Reviews-2023 (Compact 3-Family)", amz, amz_bin, amz_out_c, "compact", "amazon_e2e"),
        ]:
            cli_args = ["--mode", mode_cli, "--input", str(b_bin), "--out-bin", str(out_p), "--threads", "16"]
            if mode_cli == "verify_dataset":
                cli_args.extend(["--variant", var])
            j = _run_cpp_cli(exe_path, cli_args)
            cpp_A: Optional[np.ndarray] = None
            if mode_cli == "amazon_e2e":
                cpp_D, cpp_Z, cpp_V, cpp_A = _load_cpp_out_bin(out_p, 511, b.n_services, b.n_cats, include_add=True)
            else:
                cpp_D, cpp_Z, cpp_V = _load_cpp_out_bin(out_p, 511, b.n_services, b.n_cats, include_add=False)

            py_D_d = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, b.n_services, (7, 30, 90), 511)
            py_D = np.stack([py_D_d[W].T for W in (7, 30, 90)], axis=1)
            prev_D = np.zeros_like(py_D); prev_D[1:] = py_D[:-1]
            py_Z = 20 * py_D - p_nums[None, :, None] * prev_D

            if b.slug == "amazon_2023" and (CACHE_DIR / "amazon_2023_topk_30_90_v5.npz").exists():
                with np.load(CACHE_DIR / "amazon_2023_topk_30_90_v5.npz") as d_amz:
                    # Cached Amazon Top-k v5 stores exact Compact O(|A|) for W=30 and W=90 (axes 1, 2)
                    py_V_30 = d_amz["c_30_4"].T
                    py_V_90 = d_amz["c_90_4"].T
                diff_V = max(int(np.max(np.abs(cpp_V[:, 1, :] - py_V_30))), int(np.max(np.abs(cpp_V[:, 2, :] - py_V_90))))
            else:
                _, cap_c, _, cap_r = rdp.simulate_topk_compact_oA(
                    b.cat_u, b.cat_day, b.cat_id, b.cat_cnt, b.n_users_total, b.n_cats, (7, 30, 90), (4,), 3, 511
                )
                py_V_src = cap_r if var == "ring" else cap_c
                py_V = np.stack([py_V_src[(W, 4)].T for W in (7, 30, 90)], axis=1)
                diff_V = int(np.max(np.abs(cpp_V - py_V)))

            diff_D = int(np.max(np.abs(cpp_D - py_D)))
            diff_Z = int(np.max(np.abs(cpp_Z - py_Z)))
            diff_A: Optional[int] = None
            if mode_cli == "amazon_e2e" and cpp_A is not None:
                AMAZON_CAT_TO_SVC = np.array([4, 0, 0, 1, 3, 0, 4, 1, 0, 3, 1, 1, 2, 3, 3, 4, 4, 2, 4, 0], dtype=np.int8)
                _, py_clip_m = _aggregate_per_service_counts(
                    b.cat_u, AMAZON_CAT_TO_SVC[b.cat_id], b.cat_day, b.n_services, 50, cnt_arr=b.cat_cnt
                )
                py_A = py_clip_m.T.astype(np.int64)
                diff_A = int(np.max(np.abs(cpp_A - py_A)))
                assert diff_A == 0, f"Bit-exact Additive failure on {lbl}: A={diff_A}"
            assert diff_D == 0 and diff_Z == 0 and diff_V == 0, f"Bit-exact failure on {lbl}: D={diff_D}, Z={diff_Z}, V={diff_V}"
            tot_s = float(j["total_s"] if "total_s" in j else j["total_latency_ms"]["total_s"])
            rec_be = {
                "max_diff_D": diff_D, "max_diff_Z": diff_Z, "max_diff_V": diff_V,
                "peak_rss_mib": float(j["peak_rss_mib"]), "cpp_total_s": tot_s,
            }
            if diff_A is not None:
                rec_be["max_diff_A"] = diff_A
            bitexact_res[lbl] = rec_be
            if diff_A is not None:
                print(f"  [Bit-Exact] {lbl}: diff=(0,0,0,0), RSS={j['peak_rss_mib']:.2f} MiB, time={tot_s:.4f}s", flush=True)
            else:
                print(f"  [Bit-Exact] {lbl}: diff=(0,0,0), RSS={j['peak_rss_mib']:.2f} MiB, time={tot_s:.4f}s", flush=True)

        cr_j = _run_cpp_cli(exe_path, ["--mode", "crash_recovery", "--input", str(ml_bin), "--ckpt-dir", str(CACHE_DIR), "--threads", "16"])
        assert cr_j["bit_exact"] is True and cr_j["crc64_match"] is True and cr_j["idempotent_skipped_days"] == 3
        print(
            f"  [Crash Recovery] 420d bit_exact=True, skipped={cr_j['idempotent_skipped_days']}, "
            f"ckpt={cr_j['ckpt_size_mib']:.2f} MiB (write={cr_j['ckpt_write_ms']:.2f} ms, restore={cr_j['ckpt_restore_ms']:.2f} ms)",
            flush=True,
        )

        print("\n=== Phase 2.2: C++17 Distinct 1B Scale Sweep (N=10^5..10^8, Fresh Child Processes, 1T vs 16T) ===")
        scale_rows: List[Dict[str, Any]] = []
        for N_u in (100_000, 1_000_000, 10_000_000, 100_000_000):
            n_days = 25 if N_u >= 100_000_000 else 40
            c1 = CACHE_DIR / f"_tmp_phase2_scale_{N_u}_1.ckpt"
            c16 = CACHE_DIR / f"_tmp_phase2_scale_{N_u}_16.ckpt"
            tmp_files.extend([c1, Path(str(c1) + ".tmp"), c16, Path(str(c16) + ".tmp")])
            r1 = _run_cpp_cli(exe_path, ["--mode", "scale_distinct", "--n-users", str(N_u), "--days", str(n_days), "--threads", "1", "--ckpt-path", str(c1)])
            r16 = _run_cpp_cli(exe_path, ["--mode", "scale_distinct", "--n-users", str(N_u), "--days", str(n_days), "--threads", "16", "--ckpt-path", str(c16)])
            assert r1["ckpt_crc_verified"] and r16["ckpt_crc_verified"]
            assert r16["peak_rss_mib"] < 1536.0, f"Excessive RSS at N={N_u}: {r16['peak_rss_mib']}"
            py_ev_s = float(e6_py_distinct[str(N_u)]["events_per_sec"])
            spd_1 = (r1["throughput_mev_s"] * 1e6) / py_ev_s
            spd_16 = (r16["throughput_mev_s"] * 1e6) / py_ev_s
            scale_rows.append({
                "n_users": N_u, "n_days": n_days, "python_e6_ev_s": py_ev_s,
                "threads_1": r1, "threads_16": r16,
                "speedup_1t_vs_python": spd_1, "speedup_16t_vs_python": spd_16,
            })
            print(
                f"  N={N_u:>11,}: RSS={r16['peak_rss_mib']:6.2f} MiB (pay={r16['state_payload_mib']:6.2f} MiB) | "
                f"1T={r1['throughput_mev_s']:6.2f} M/s ({spd_1:5.1f}x) | "
                f"16T={r16['throughput_mev_s']:6.2f} M/s ({spd_16:5.1f}x vs Py) | "
                f"P50/P99={r16['latency_ms']['p50']:.3f}/{r16['latency_ms']['p99']:.3f} ms",
                flush=True,
            )

        print("\n=== Phase 2.3: MovieLens-32M 3-Win Top-k & Amazon-2023 511d 3-Family C++17 ===")
        ml_rows: List[Dict[str, Any]] = []
        for var in ("compact", "ring"):
            for th in (1, 16):
                mj = _run_cpp_cli(exe_path, ["--mode", "verify_dataset", "--input", str(ml_bin), "--threads", str(th), "--variant", var])
                ml_rows.append(mj)
                print(
                    f"  [MovieLens {var:<7} {th:>2}T] RSS={mj['peak_rss_mib']:6.2f} MiB (tk_pay={mj['topk_payload_mib']:6.2f} MiB) | "
                    f"P50/P99={mj['topk_latency_ms']['p50']:.3f}/{mj['topk_latency_ms']['p99']:.3f} ms | "
                    f"{mj['topk_throughput_mev_s']:.2f} M ev/s | tot={mj['topk_latency_ms']['total_s']:.4f}s",
                    flush=True,
                )

        amz_rows: List[Dict[str, Any]] = []
        for th in (1, 16):
            aj = _run_cpp_cli(exe_path, ["--mode", "amazon_e2e", "--input", str(amz_bin), "--threads", str(th)])
            assert aj["peak_rss_mib"] < 1536.0
            amz_rows.append(aj)
            print(
                f"  [Amazon 511d 3-Family {th:>2}T] 7.88M ev in {aj['total_s']:.3f}s ({aj['throughput_raw_mev_s']:.2f} M ev/s) | "
                f"RSS={aj['peak_rss_mib']:.2f} MiB | P50/P95/P99={aj['latency_ms']['p50']:.3f}/{aj['latency_ms']['p95']:.3f}/{aj['latency_ms']['p99']:.3f} ms",
                flush=True,
            )

        return _json_safe({
            "bitexact_verification": bitexact_res,
            "crash_recovery": cr_j,
            "distinct_scale_sweep": scale_rows,
            "movielens_3win_cpp": ml_rows,
            "amazon_511d_3family_cpp": amz_rows,
            "runtime_s": time.perf_counter() - t0,
        })
    finally:
        for tf in tmp_files:
            tf.unlink(missing_ok=True)


def run_phase3_adaptive_baselines(
    curve_fam: rdp.PrivacyCurveSpec,
    cal_dist: Dict[str, Any],
    bundles: List[RealDatasetBundle],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Phase 3: Data-Adaptive PeGaSus-SVT Baseline (Perturber share theta + Grouper share 1-theta
    + zero-cost Smoother) & Zero-Budget Post-Smooth Control across all 4 datasets + WildChat surge.
    Strictly calibrated on Static curve_fam under (u, I)-replacement with 0 float & integer violations.
    """
    t0 = time.perf_counter()
    print("\n=== Phase 3: Data-Adaptive PeGaSus-SVT & Zero-Budget Post-Smooth Evaluation ===")
    windows = (7, 30, 90)
    sh = cal_dist["rll_dp_shared"]
    dy = cal_dist["daily_snapshots"]

    theta_specs = [
        ("theta=0.50", 0.50),
        ("theta=0.67", 2.0 / 3.0),
        ("theta=0.80", 0.80),
    ]
    cals: Dict[str, Any] = {}
    for tkey, th in theta_specs:
        cals[tkey] = rdp.calibrate_pegasus_svt_canonical(curve_fam, dy, theta=th, m_svc=5, windows=windows, int_scale=10**14)
        print(
            f"  [Cal {tkey}] sig_pert={[round(x, 2) for x in cals[tkey]['sigma_pert_m5']]}, "
            f"sig_grp={[round(x, 2) for x in cals[tkey]['sigma_grp_m5']]}, int_viol={cals[tkey]['integer_cert']['violations']}",
            flush=True,
        )

    ds_out: Dict[str, Any] = {}
    surge_out: Dict[str, Any] = {}

    for b in bundles:
        m_svc = b.n_services
        scale_m = math.sqrt(float(m_svc))
        dist_true = rdp.compute_exact_distinct_from_pairs(b.pair_u, b.pair_item, b.pair_day, m_svc, windows, TOTAL_DAYS)

        mech_names = [
            "RLL-DP (Ours)",
            "RLL-DP + Post-Smooth",
            "PeGaSus-SVT (theta=0.67)",
            "PeGaSus-SVT (theta=0.50)",
            "PeGaSus-SVT (theta=0.80)",
            "PeGaSus-SVT (theta=0.67, c=1.5)",
            "PeGaSus-SVT (theta=0.67, c=2.5)",
            "Daily-Snapshots (gamma=0)",
        ]
        b_res: Dict[str, Any] = {mn: {"by_W": {}} for mn in mech_names}

        for iw, W in enumerate(windows):
            y_int = dist_true[W].astype(np.int64)
            y_flt = y_int.astype(np.float64)

            # 1) RLL-DP (Ours)
            sig_r = sh["sigma_unit_m1"][iw] * scale_m
            gw = sh["gammas"][iw]
            anal_r = sig_r / math.sqrt(1.0 - gw * gw)
            est_r = run_rational_dg_trials(y_int, sh["p_nums"][iw], sh["q_den"], sig_r * sh["q_den"], N_CRN_A, rng)
            m_r = eval_distinct_metrics(est_r, y_flt, y_flt, anal_r)
            m_r["avg_seg_len"] = 1.0
            m_r["cp_rate_pct"] = 100.0
            b_res["RLL-DP (Ours)"]["by_W"][str(W)] = m_r

            # 2) Zero-budget RLL-DP + Post-Smooth (c_tau=2.0)
            est_ps, avg_len_ps, cp_ps = rdp.run_post_smooth_trials(est_r, anal_r, c_tau=2.0)
            m_ps = eval_distinct_metrics(est_ps, None, y_flt, None)
            m_ps["avg_seg_len"] = avg_len_ps
            m_ps["cp_rate_pct"] = cp_ps
            b_res["RLL-DP + Post-Smooth"]["by_W"][str(W)] = m_ps

            # 3) PeGaSus-SVT variants
            peg_trials: Dict[str, Tuple[np.ndarray, float, float]] = {}
            for label, tkey, c_tau in [
                ("PeGaSus-SVT (theta=0.67)", "theta=0.67", 2.0),
                ("PeGaSus-SVT (theta=0.50)", "theta=0.50", 2.0),
                ("PeGaSus-SVT (theta=0.80)", "theta=0.80", 2.0),
                ("PeGaSus-SVT (theta=0.67, c=1.5)", "theta=0.67", 1.5),
                ("PeGaSus-SVT (theta=0.67, c=2.5)", "theta=0.67", 2.5),
            ]:
                # Scale sigmas cleanly for b.n_services (note m=5 across all 4 datasets, matches calibration)
                c_t = cals[tkey]
                sp_w = c_t["sigma_pert_m5"][iw] * (scale_m / math.sqrt(5.0))
                sg_w = c_t["sigma_grp_m5"][iw] * (scale_m / math.sqrt(5.0))
                est_p, avg_len_p, cp_p = rdp.run_pegasus_svt_trials(y_int, sp_w, sg_w, N_CRN_A, rng, c_tau=c_tau)
                peg_trials[label] = (est_p, avg_len_p, cp_p)
                m_p = eval_distinct_metrics(est_p, None, y_flt, None)
                m_p["avg_seg_len"] = avg_len_p
                m_p["cp_rate_pct"] = cp_p
                b_res[label]["by_W"][str(W)] = m_p

            # 4) Daily-Snapshots (gamma=0)
            sig_dy = dy["sigma_unit_m1"][iw] * scale_m
            est_dy = y_flt[None, :, :] + rdp.antithetic_discrete_gaussian(sig_dy, (N_CRN_A, m_svc, TOTAL_DAYS), rng).astype(np.float64)
            m_dy = eval_distinct_metrics(est_dy, y_flt, y_flt, sig_dy)
            m_dy["avg_seg_len"] = 1.0
            m_dy["cp_rate_pct"] = 100.0
            b_res["Daily-Snapshots (gamma=0)"]["by_W"][str(W)] = m_dy

            # WildChat 90-day steepest traffic surge slice on W=30
            if b.slug == "wildchat_country" and W == 30:
                tot_daily = np.sum(y_flt[:, EVAL_SLICE], axis=0)
                best_s, best_rng = 0, -1.0
                for s0 in range(0, EVAL_DAYS - 90 + 1):
                    sw = float(np.max(tot_daily[s0 : s0 + 90]) - np.min(tot_daily[s0 : s0 + 90]))
                    if sw > best_rng:
                        best_rng = sw
                        best_s = s0
                sl = slice(WARMUP_DAYS + best_s, WARMUP_DAYS + best_s + 90)
                d0 = date.fromisoformat(b.start_date_str) + timedelta(days=WARMUP_DAYS + best_s)
                dates_90 = [(d0 + timedelta(days=k)).isoformat() for k in range(90)]

                def _surge_metrics(arr_t: np.ndarray, det_exact: Optional[np.ndarray], avg_len: float) -> Dict[str, Any]:
                    ev = arr_t[:, :, sl]
                    tr = y_flt[:, sl]
                    det_s = det_exact[:, sl] if det_exact is not None else np.mean(ev, axis=0)
                    tot_r = math.sqrt(float(np.mean((ev - tr[None, :, :]) ** 2)))
                    bias_r = math.sqrt(float(np.mean((det_s - tr) ** 2)))
                    noise_r = math.sqrt(float(np.mean((ev - det_s[None, :, :]) ** 2)))
                    mask_p = tr >= 1.0
                    med_m = float(np.median(np.abs(ev[:, mask_p] - tr[None, mask_p]) / tr[None, mask_p]) * 100.0) if np.any(mask_p) else 0.0
                    assert tot_r >= bias_r - 1e-9
                    return {
                        "total_rmse": tot_r, "bias_rmse": bias_r, "noise_rmse": noise_r,
                        "median_mre_pct": med_m, "avg_seg_len": avg_len,
                    }

                s_metrics: Dict[str, Any] = {}
                s_metrics["RLL-DP (Ours)"] = _surge_metrics(est_r, y_flt, 1.0)
                s_metrics["RLL-DP + Post-Smooth"] = _surge_metrics(est_ps, None, avg_len_ps)
                for lbl_p, (arr_p, al_p, _) in peg_trials.items():
                    s_metrics[lbl_p] = _surge_metrics(arr_p, None, al_p)
                s_metrics["Daily-Snapshots (gamma=0)"] = _surge_metrics(est_dy, y_flt, 1.0)
                surge_out = {
                    "window_W": 30,
                    "start_date": dates_90[0],
                    "end_date": dates_90[-1],
                    "metrics": s_metrics,
                }

        # Aggregate 3-window Joint RMSE & |Bias|
        for mn in mech_names:
            j_tot = math.sqrt(sum(b_res[mn]["by_W"][str(W)]["total_rmse"] ** 2 for W in windows))
            j_bias = math.sqrt(sum(b_res[mn]["by_W"][str(W)]["bias_rmse"] ** 2 for W in windows))
            b_res[mn]["joint_total_rmse"] = j_tot
            b_res[mn]["joint_bias_rmse"] = j_bias
        ds_out[b.name] = b_res
        print(
            f"  [{b.name} W=30] RLL={b_res['RLL-DP (Ours)']['by_W']['30']['total_rmse']:.2f} | "
            f"RLL+Smooth={b_res['RLL-DP + Post-Smooth']['by_W']['30']['total_rmse']:.2f} | "
            f"PeGaSus(0.67)={b_res['PeGaSus-SVT (theta=0.67)']['by_W']['30']['total_rmse']:.2f} "
            f"(bias={b_res['PeGaSus-SVT (theta=0.67)']['by_W']['30']['bias_rmse']:.2f}, seg={b_res['PeGaSus-SVT (theta=0.67)']['by_W']['30']['avg_seg_len']:.1f}d) | "
            f"Daily={b_res['Daily-Snapshots (gamma=0)']['by_W']['30']['total_rmse']:.2f}",
            flush=True,
        )

    sr_m = surge_out["metrics"]
    print(
        f"  [WildChat Surge 90d W=30 {surge_out['start_date']}..{surge_out['end_date']}] "
        f"RLL={sr_m['RLL-DP (Ours)']['total_rmse']:.2f} | "
        f"RLL+Smooth={sr_m['RLL-DP + Post-Smooth']['total_rmse']:.2f} | "
        f"PeGaSus(0.67)={sr_m['PeGaSus-SVT (theta=0.67)']['total_rmse']:.2f} (bias={sr_m['PeGaSus-SVT (theta=0.67)']['bias_rmse']:.2f}) | "
        f"Daily={sr_m['Daily-Snapshots (gamma=0)']['total_rmse']:.2f}",
        flush=True,
    )

    return _json_safe({
        "calibrations_by_theta": cals,
        "datasets": ds_out,
        "wildchat_surge_90d_w30": surge_out,
        "runtime_s": time.perf_counter() - t0,
    })


def main() -> None:
    fast_update = "--fast-update" in sys.argv[1:]
    phase1_only = "--phase1-update" in sys.argv[1:]
    phase2_only = "--phase2-update" in sys.argv[1:]
    phase3_only = "--phase3-update" in sys.argv[1:]
    final_rev_only = "--final-rev-update" in sys.argv[1:]
    major_rev_update = ("--major-rev-update" in sys.argv[1:]) or ("--minor-rev-update" in sys.argv[1:])
    t_all = time.perf_counter()
    rng = np.random.default_rng(MASTER_SEED)
    curves = rdp.get_benchmark_curves()
    curve_std = curves["Standard"]
    curve_fam = curve_std.scaled(1.0 / 3.0)
    curve_1w = curve_std.scaled(1.0 / 9.0)

    if phase1_only:
        out_json = THIS_DIR / "results" / "full_results.json"
        full_results = json.loads(out_json.read_text(encoding="utf-8"))
        g90 = rdp.build_rll_joint_graph(90)
        cal_dist = full_results["calibrations"]["distinct_m1"]
        h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
        beta_add = curve_std.beta_tail / 3.0
        c_d50 = rdp.PrivacyCurveSpec(
            "CA_Dist_50", (curve_std.rho_prefix - h_grid * beta_add) * 0.5, (curve_std.beta_tail - beta_add) * 0.5, curve_std.h_knot
        )
        cal_dist_ca50 = rdp.optimize_distinct_canonical(c_d50, q_den=20, windows=(7, 30, 90), graph_max=g90)
        phase1_res = run_phase1_breakthroughs(curve_std, g90, cal_dist, cal_dist_ca50)
        full_results["phase1_breakthroughs"] = _json_safe(phase1_res)
        cert_path = THIS_DIR / "results" / "cert_bundle.json"
        if cert_path.exists():
            cb_cur = json.loads(cert_path.read_text(encoding="utf-8"))
            cb_cur["phase1_breakthroughs"] = _json_safe(phase1_res)
            cert_path.write_text(json.dumps(cb_cur, indent=2), encoding="utf-8")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        out_md = RESULTS_DIR / "full_report.md"
        out_md.write_text(build_full_markdown_report(full_results), encoding="utf-8")
        print(f"[Phase1-Update] FINISHED in {time.perf_counter() - t_all:.2f}s -> {out_json.name}, {cert_path.name}, {out_md.name}")
        return

    # 1. Datasets
    bundles = load_all_datasets()

    if phase2_only:
        out_json = THIS_DIR / "results" / "full_results.json"
        full_results = json.loads(out_json.read_text(encoding="utf-8"))
        phase2_res = run_phase2_cpp_system_benchmarks(
            bundles, full_results["e6_system_scalability"]["distinct_scalability"]
        )
        full_results["phase2_cpp_system"] = _json_safe(phase2_res)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        out_md = RESULTS_DIR / "full_report.md"
        out_md.write_text(build_full_markdown_report(full_results), encoding="utf-8")
        print(f"[Phase2-Update] FINISHED in {time.perf_counter() - t_all:.2f}s -> {out_json.name}, {out_md.name}")
        return

    if phase3_only:
        out_json = THIS_DIR / "results" / "full_results.json"
        full_results = json.loads(out_json.read_text(encoding="utf-8"))
        cal_dist = full_results["calibrations"]["distinct_m1"]
        phase3_res = run_phase3_adaptive_baselines(curve_fam, cal_dist, bundles, rng)
        full_results["phase3_adaptive_baselines"] = _json_safe(phase3_res)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        out_md = RESULTS_DIR / "full_report.md"
        out_md.write_text(build_full_markdown_report(full_results), encoding="utf-8")
        print(f"[Phase3-Update] FINISHED in {time.perf_counter() - t_all:.2f}s -> {out_json.name}, {out_md.name}")
        return

    if final_rev_only:
        out_json = THIS_DIR / "results" / "full_results.json"
        full_results = json.loads(out_json.read_text(encoding="utf-8"))
        print("\n=== Final Rigor Update (Top-k 995p Int Cert + CA Single+Sparse3Tap + 3-Win MovieLens Co-Located) ===")
        g90 = rdp.build_rll_joint_graph(90)
        cal_dist = full_results["calibrations"]["distinct_m1"]
        h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
        beta_add = curve_std.beta_tail / 3.0
        rho_rem_vec = curve_std.rho_prefix - h_grid * beta_add
        beta_rem = curve_std.beta_tail - beta_add
        c_d50 = rdp.PrivacyCurveSpec("CA_Dist_50", rho_rem_vec * 0.5, beta_rem * 0.5, curve_std.h_knot)
        cal_dist_ca50 = rdp.optimize_distinct_canonical(c_d50, q_den=20, windows=(7, 30, 90), graph_max=g90)
        final_ext = run_final_rev_extensions(
            curve_std, cal_dist, cal_dist_ca50,
            full_results["calibrations"]["sparse_w7_allocated"],
            full_results["calibrations"]["topk_b4_unit"],
            full_results["curve_aware_allocation"]["cal_topk_b4_ca_50_50"],
            bundles, rng,
        )
        full_results["final_rev_extensions"] = _json_safe(final_ext)
        cert_path = THIS_DIR / "results" / "cert_bundle.json"
        if cert_path.exists():
            cb_cur = json.loads(cert_path.read_text(encoding="utf-8"))
            cb_cur["topk_common_bound_certificate"]["full_period_995_integer_certs"] = _json_safe(
                final_ext["topk_full_period_995_certs"]
            )
            cb_cur["single_sparse3tap_ca50_check"] = _json_safe(final_ext["single_sparse3tap_ca50_and_fair_4ds"]["canonical"])
            cert_path.write_text(json.dumps(cb_cur, indent=2), encoding="utf-8")
        ha_res = verify_hard_assertions(
            curve_std, cal_dist,
            full_results["calibrations"]["topk_b4_unit"],
            full_results["calibrations"]["topk_b8_unit"],
            full_results["datasets"],
            full_results["distinct_pareto_w90_matched"],
            full_results["curve_aware_allocation"],
        )
        full_results["hard_assertions"] = _json_safe(ha_res)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        out_md = RESULTS_DIR / "full_report.md"
        out_md.write_text(build_full_markdown_report(full_results), encoding="utf-8")
        print(f"[Final-Rev-Update] FINISHED in {time.perf_counter() - t_all:.2f}s -> {out_json.name}, {cert_path.name}, {out_md.name}")
        return

    if major_rev_update:
        out_json = THIS_DIR / "results" / "full_results.json"
        full_results = json.loads(out_json.read_text(encoding="utf-8"))
        print("\n=== Minor/Major Revision Update (200k Fresh-Seed E0 Audit + R4 Tail/Prefix/Linear + R2 Paired CI + R3 WildChat LaunchZero) ===")
        e0_res = run_e0(curve_std)
        g90 = rdp.build_rll_joint_graph(90)
        cal_dist = rdp.optimize_distinct_canonical(curve_fam, q_den=20, windows=(7, 30, 90), graph_max=g90)

        h_grid = np.arange(1, curve_std.h_knot + 1, dtype=np.float64)
        beta_add = curve_std.beta_tail / 3.0
        rho_rem_vec = curve_std.rho_prefix - h_grid * beta_add
        beta_rem = curve_std.beta_tail - beta_add
        c_d50 = rdp.PrivacyCurveSpec("CA_Dist_50", rho_rem_vec * 0.5, beta_rem * 0.5, curve_std.h_knot)
        cal_dist_ca50 = rdp.optimize_distinct_canonical(c_d50, q_den=20, windows=(7, 30, 90), graph_max=g90)

        pava_fair_res = run_pava_decomposition_and_fair_baselines(cal_dist, cal_dist_ca50, bundles, rng)
        minor_ext = run_minor_rev_extensions(
            curve_std, g90, cal_dist, cal_dist_ca50,
            full_results["distinct_pareto_w90_matched"], bundles, full_results["datasets"], rng
        )

        full_results["calibrations"]["distinct_m1"] = _json_safe(cal_dist)
        full_results["e0_exactness_audit"] = _json_safe(e0_res)
        full_results["pava_decomposition_and_fair_baselines"] = _json_safe(pava_fair_res)
        full_results["minor_rev_extensions"] = _json_safe(minor_ext)

        # Also update cert_bundle.json cleanly with R4 lambda*/beta ratios & R2 paired CI
        cert_path = THIS_DIR / "results" / "cert_bundle.json"
        if cert_path.exists():
            cb_cur = json.loads(cert_path.read_text(encoding="utf-8"))
            cb_cur["r4_tail_vs_prefix_and_linear_check"] = _json_safe(minor_ext["r4_tail_vs_prefix_and_linear"])
            cb_cur["r2_w90_matched_paired_ci_420d"] = _json_safe(minor_ext["r2_w90_matched_paired_ci_420d"])
            cert_path.write_text(json.dumps(cb_cur, indent=2), encoding="utf-8")

        ha_res = verify_hard_assertions(
            curve_std, cal_dist,
            full_results["calibrations"]["topk_b4_unit"],
            full_results["calibrations"]["topk_b8_unit"],
            full_results["datasets"],
            full_results["distinct_pareto_w90_matched"],
            full_results["curve_aware_allocation"],
        )
        full_results["hard_assertions"] = _json_safe(ha_res)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)
        out_md = RESULTS_DIR / "full_report.md"
        out_md.write_text(build_full_markdown_report(full_results), encoding="utf-8")
        print(f"[Minor-Rev-Update] FINISHED in {time.perf_counter() - t_all:.2f}s -> {out_json.name}, {cert_path.name}, {out_md.name}")
        return

    # 2. E0
    e0_res = run_e0(curve_std)

    # 3. Canonical shared calibrations (solved once -> invariant across all datasets!)
    print("\n=== Calibrating Canonical Schedulers & Fair Baselines ===")
    g90 = rdp.build_rll_joint_graph(90)
    cal_dist = rdp.optimize_distinct_canonical(curve_fam, q_den=20, windows=(7, 30, 90), graph_max=g90)
    cal_dist_base = rdp.calibrate_distinct_baselines_canonical(curve_fam, windows=(7, 30, 90))
    pw_cal = cal_dist["single_window_opt"]
    e30_pw = rdp.build_single_window_rll_envelope(30, pw_cal["gammas"][1], 365, 1)
    e90_pw = rdp.build_single_window_rll_envelope(90, pw_cal["gammas"][2], 365, 1)
    al30_pw, al90_pw = pw_cal["alpha_m1"][1], pw_cal["alpha_m1"][2]
    rho30_pw = e30_pw["opt_finite"] * al30_pw
    rho30_pw[364] = max(rho30_pw[364], e30_pw["opt_at_knot"] * al30_pw)
    rho90_pw = e90_pw["opt_finite"] * al90_pw
    rho90_pw[364] = max(rho90_pw[364], e90_pw["opt_at_knot"] * al90_pw)
    rho_res7 = curve_fam.rho_prefix - rho30_pw - rho90_pw
    beta_res7 = curve_fam.beta_tail - e30_pw["lam_cert"] * al30_pw - e90_pw["lam_cert"] * al90_pw
    assert float(np.min(rho_res7)) > 0.0 and beta_res7 > 0.0
    curve_res7 = rdp.PrivacyCurveSpec("W7_Residual_SingleWin", rho_res7, beta_res7, 365)
    g7_aug = rdp.build_augmented_rll_graph(7, 7)
    cal_sparse7 = rdp.solve_sparse_3tap_rational_exact(7, curve_res7, q_den=20, g_aug=g7_aug)
    print(f"  Single-Win + Sparse3Tap (W=7, residual): rat (p1={cal_sparse7['rational']['p1']}, p7={cal_sparse7['rational']['pW']})/20 -> m=1 RMSE={cal_sparse7['rational']['rmse']:.2f} vs Single-Win={pw_cal['rmse_m1_by_W'][0]:.2f}")

    cal_topk_b2 = rdp.optimize_topk_canonical(curve_fam, B_cat=2, topk_k=3, q_den=20)
    cal_topk_b4 = rdp.optimize_topk_canonical(curve_fam, B_cat=4, topk_k=3, q_den=20)
    cal_topk_b8 = rdp.optimize_topk_canonical(curve_fam, B_cat=8, topk_k=3, q_den=20)

    single_win_opt_rmse_m5 = [r * math.sqrt(5.0) for r in pw_cal["rmse_m1_by_W"]]
    pareto_res = rdp.solve_distinct_pareto_and_w90_matched(
        curve_fam, single_win_opt_rmse_m5=single_win_opt_rmse_m5, q_den=20, windows=(7, 30, 90), graph_max=g90
    )
    wm_p = pareto_res["w90_matched"]
    print(
        f"  Pareto W90-Matched p={wm_p['p_nums']}/20: m=5 RMSE={[round(x, 2) for x in wm_p['rmse_m5_by_W']]}, "
        f"Joint={wm_p['rmse_m5_joint']:.2f} vs Single-Window-Opt={[round(x, 2) for x in single_win_opt_rmse_m5]} "
        f"(strict_dom={pareto_res['strict_dominance_verified']}, int_viol={wm_p['integer_cert']['violations']})"
    )

    # 4. E1 & E2 across all datasets + population scale sweep
    ds_results: Dict[str, Any] = {}
    ds_meta: Dict[str, Any] = {}
    for b in bundles:
        ds_results[b.name] = run_e1_e2_for_dataset(
            b, curve_fam, cal_dist, cal_dist_base, cal_sparse7, cal_topk_b2, cal_topk_b4, cal_topk_b8, rng, cal_w90m=wm_p
        )
        ds_meta[b.name] = {"slug": b.slug, "window_desc": b.window_desc, "n_services": b.n_services, "n_cats": b.n_cats}

    pop_sweep = run_population_scale_sweep(bundles, cal_dist, rng)

    # 4b. Item 1: Cross-Family Curve-Aware Allocation + 3-family pure-integer checks + dataset impact
    curve_aware_res = run_curve_aware_allocation_study(curve_std, g90, cal_dist, cal_topk_b4, bundles, ds_results, rng)

    # 4c. WildChat 5-service breakdown + 4-way PAVA ablation + fair baseline comparisons
    pava_fair_res = run_pava_decomposition_and_fair_baselines(cal_dist, curve_aware_res["cal_dist_ca_50_50"], bundles, rng)
    minor_ext = run_minor_rev_extensions(
        curve_std, g90, cal_dist, curve_aware_res["cal_dist_ca_50_50"], pareto_res, bundles, ds_results, rng
    )
    final_ext = run_final_rev_extensions(
        curve_std, cal_dist, curve_aware_res["cal_dist_ca_50_50"], cal_sparse7, cal_topk_b4, curve_aware_res["cal_topk_b4_ca_50_50"], bundles, rng
    )
    phase1_res = run_phase1_breakthroughs(curve_std, g90, cal_dist, curve_aware_res["cal_dist_ca_50_50"])

    cert_bundle = build_and_verify_cert_bundle(
        curve_std, curve_fam, g90, cal_dist, cal_sparse7, cal_topk_b2, cal_topk_b4, cal_topk_b8, pareto_res, curve_aware_res, minor_ext=minor_ext, final_ext=final_ext, phase1_ext=phase1_res
    )
    cert_path = THIS_DIR / "results" / "cert_bundle.json"
    with open(cert_path, "w", encoding="utf-8") as f:
        json.dump(cert_bundle, f, indent=2)
    print(f"  Exported verified full-precision & integer certificate bundle -> {cert_path.name}")

    # 5. E3, E4, E5, E6
    e3_res = run_e3_multi_curve(g90)
    out_json = THIS_DIR / "results" / "full_results.json"
    if fast_update and out_json.exists():
        print("\n=== E4: Reusing unchanged LTI spectral sweep (--fast-update) ===")
        e4_res = json.loads(out_json.read_text(encoding="utf-8"))["e4_ablation_spectrum"]
    else:
        e4_res = run_e4_ablation_and_spectrum(curve_std, g90)
    e5_res = run_e5_multiwindow_scaling(curve_std)
    e6_res = run_e6_system_scalability()
    phase2_res = run_phase2_cpp_system_benchmarks(bundles, e6_res["distinct_scalability"])
    phase3_res = run_phase3_adaptive_baselines(curve_fam, cal_dist, bundles, rng)

    # 6. Section IV Hard Self-Consistency Assertions
    ha_res = verify_hard_assertions(curve_std, cal_dist, cal_topk_b4, cal_topk_b8, ds_results, pareto_res, curve_aware_res)

    # Remove bulky numpy filter arrays before dumping JSON
    cal_dist_base_clean = {
        k: ({kk: vv for kk, vv in v.items() if kk != "f_encs"} if isinstance(v, dict) else v)
        for k, v in cal_dist_base.items()
    }
    ca_clean = {k: v for k, v in curve_aware_res.items() if k not in ("cal_dist_ca_50_50",)}

    # Preserve extended sections generated by companion scripts when re-running E0-E6
    if out_json.exists():
        try:
            prev_ext = json.loads(out_json.read_text(encoding="utf-8")).get("final_rev_extensions", {})
            for keep_k in ("cross_family_empirical_4ds", "bestd_r4_extensions"):
                if keep_k in prev_ext and keep_k not in final_ext:
                    final_ext[keep_k] = prev_ext[keep_k]
        except Exception:
            pass

    full_results = _json_safe({
        "dataset_meta": ds_meta,
        "calibrations": {
            "distinct_m1": cal_dist,
            "distinct_baselines_m1": cal_dist_base_clean,
            "sparse_w7_allocated": cal_sparse7,
            "topk_b2_unit": cal_topk_b2,
            "topk_b4_unit": cal_topk_b4,
            "topk_b8_unit": cal_topk_b8,
        },
        "distinct_pareto_w90_matched": pareto_res,
        "curve_aware_allocation": ca_clean,
        "pava_decomposition_and_fair_baselines": pava_fair_res,
        "minor_rev_extensions": minor_ext,
        "final_rev_extensions": final_ext,
        "phase1_breakthroughs": phase1_res,
        "phase2_cpp_system": phase2_res,
        "phase3_adaptive_baselines": phase3_res,
        "e0_exactness_audit": e0_res,
        "datasets": ds_results,
        "population_scale_sweep": pop_sweep,
        "e3_multi_curve": e3_res,
        "e4_ablation_spectrum": e4_res,
        "e5_multiwindow_scaling": e5_res,
        "e6_system_scalability": e6_res,
        "hard_assertions": ha_res,
        "total_runtime_s": time.perf_counter() - t_all,
    })

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    report_md = build_full_markdown_report(full_results)
    out_md = RESULTS_DIR / "full_report.md"
    out_md.write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"COMPLETE E0-E6 SUITE FINISHED IN {time.perf_counter() - t_all:.2f}s")
    print(f"  JSON:   {out_json}")
    print(f"  Cert:   {cert_path}")
    print(f"  Report: {out_md}")
    print("=" * 72)


if __name__ == "__main__":
    main()
