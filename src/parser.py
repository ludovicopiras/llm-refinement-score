"""
parser.py — reusable parsing functions for the ChatGPT export dataset.

NOT executable as a script. Import from build_dataset.py or notebooks.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

# Issues 2 & 3: langdetect imported once at module level with fixed seed.
# If not installed, _LANGDETECT_AVAILABLE=False and all languages → "unknown".
_LANGDETECT_AVAILABLE = False
try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0          # deterministic output across runs
    _LANGDETECT_AVAILABLE = True
except ImportError:
    logger.warning(
        "langdetect not installed — feat__u1_lang will be 'unknown' for all rows. "
        "Run: pip install langdetect"
    )


# ---------------------------------------------------------------------------
# Low-level message filter
# ---------------------------------------------------------------------------

def is_visible(message: dict | None) -> bool:
    """
    Return True iff a message node counts as a visible conversational turn.

    A message is visible iff ALL of:
      - it is not null
      - author.role is 'user' or 'assistant'  (drops 'system' and 'tool')
      - is_visually_hidden_from_conversation is not True
      - content.parts contains at least one non-empty string
    """
    if message is None:
        return False
    role = message.get("author", {}).get("role")
    if role not in ("user", "assistant"):
        return False
    if message.get("metadata", {}).get("is_visually_hidden_from_conversation") is True:
        return False
    parts = message.get("content", {}).get("parts", [])
    return any(isinstance(p, str) and p.strip() for p in parts)


# ---------------------------------------------------------------------------
# Linearization
# ---------------------------------------------------------------------------

def linearize(conversation: dict) -> list[dict]:
    """
    Reconstruct the active branch of a conversation tree in chronological order.

    Walk from current_node up to root via parent pointers, reverse the chain,
    then keep only visible messages. Each returned dict has:
        role, text, create_time, content_type,
        has_dict_part, model_slug, has_citations
    """
    mapping = conversation.get("mapping", {})
    node_id = conversation.get("current_node")

    # Walk up the parent chain (guard against cycles in malformed data)
    chain: list[str] = []
    seen: set[str] = set()
    while node_id is not None and node_id in mapping:
        if node_id in seen:
            break
        seen.add(node_id)
        chain.append(node_id)
        node_id = mapping[node_id].get("parent")
    chain.reverse()

    out: list[dict] = []
    for nid in chain:
        msg = mapping.get(nid, {}).get("message")
        if not is_visible(msg):
            continue

        parts = msg.get("content", {}).get("parts", [])
        # Join only string parts; dict parts are multimodal attachments
        text = "\n".join(p for p in parts if isinstance(p, str) and p.strip())
        has_dict_part = any(isinstance(p, dict) for p in parts)

        meta = msg.get("metadata") or {}
        out.append({
            "role":          msg.get("author", {}).get("role"),
            "text":          text,
            "create_time":   msg.get("create_time"),
            "content_type":  msg.get("content", {}).get("content_type"),
            "has_dict_part": has_dict_part,
            "model_slug":    meta.get("model_slug"),
            # True if this message carries web citations or content references
            "has_citations": bool(meta.get("citations") or meta.get("content_references")),
        })
    return out


# ---------------------------------------------------------------------------
# Turn-block collapsing
# ---------------------------------------------------------------------------

def collapse_blocks(messages: list[dict]) -> list[dict]:
    """
    Merge consecutive same-role messages into one turn block.

    The assistant sometimes splits a long answer across multiple messages;
    the user rarely submits two in a row. Either way, each uninterrupted
    run of the same role is treated as a single turn.

    Each block has:
        role, text, create_times, has_dict_part,
        content_types, model_slug, has_citations, has_code
    """
    blocks: list[dict] = []
    for m in messages:
        if blocks and blocks[-1]["role"] == m["role"]:
            b = blocks[-1]
            b["texts"].append(m["text"])
            b["create_times"].append(m["create_time"])
            b["has_dict_part"] = b["has_dict_part"] or m["has_dict_part"]
            b["content_types"].append(m["content_type"])
            # keep the first non-null model slug encountered
            if b["model_slug"] is None:
                b["model_slug"] = m["model_slug"]
            b["has_citations"] = b["has_citations"] or m["has_citations"]
        else:
            blocks.append({
                "role":          m["role"],
                "texts":         [m["text"]],
                "create_times":  [m["create_time"]],
                "has_dict_part": m["has_dict_part"],
                "content_types": [m["content_type"]],
                "model_slug":    m["model_slug"],
                "has_citations": m["has_citations"],
            })

    # Flatten texts and derive has_code for each block
    for b in blocks:
        b["text"] = "\n".join(b["texts"])
        b["has_code"] = (
            any(ct == "code" for ct in b["content_types"])
            or "```" in b["text"]
        )
    return blocks


# ---------------------------------------------------------------------------
# Row extraction
# ---------------------------------------------------------------------------

def _safe_datetime(ts) -> datetime | None:
    """Convert a unix timestamp to a datetime; return None on failure."""
    try:
        return datetime.fromtimestamp(float(ts))
    except (TypeError, ValueError, OSError):
        return None


def extract_row(conversation: dict, source_file: str) -> dict | None:
    """
    Extract one dataset row (the opening triple U1 -> A1 -> U2) from a
    conversation. Returns None if no valid U1->A1 pair exists.

    Column naming convention:
      (no prefix)  identity + text fields
      feat__*      model-safe features (all observable before/during A1)
      meta__*      EDA-only columns — must never enter training
    """
    try:
        conv_id = conversation.get("conversation_id") or conversation.get("id", "")
        linear  = linearize(conversation)
        blocks  = collapse_blocks(linear)

        if not blocks:
            return None

        # Locate U1, A1, U2 by scanning in order (roles may not start with user)
        u1_idx = next((i for i, b in enumerate(blocks) if b["role"] == "user"), None)
        if u1_idx is None:
            return None

        a1_idx = next(
            (i for i in range(u1_idx + 1, len(blocks)) if blocks[i]["role"] == "assistant"),
            None,
        )
        if a1_idx is None:
            return None  # no assistant answer — drop

        u2_idx = next(
            (i for i in range(a1_idx + 1, len(blocks)) if blocks[i]["role"] == "user"),
            None,
        )

        u1 = blocks[u1_idx]
        a1 = blocks[a1_idx]
        u2 = blocks[u2_idx] if u2_idx is not None else None

        # Temporal features from the first timestamp in U1
        u1_ts = next((t for t in u1["create_times"] if t is not None), None)
        u1_dt = _safe_datetime(u1_ts)
        hour_of_day = u1_dt.hour      if u1_dt else -1
        day_of_week = u1_dt.weekday() if u1_dt else -1

        # Model slug from A1; strip stray quotes that appear in older exports
        model_slug = a1.get("model_slug") or "unknown"
        if isinstance(model_slug, str):
            model_slug = model_slug.strip("'\"")

        # Issues 3 & 4: use module-level flag; threshold 20 chars for reliability.
        # Only "it"/"en" accepted — anything else collapses to "unknown".
        u1_lang = "unknown"
        if _LANGDETECT_AVAILABLE and len(u1["text"]) > 20:
            try:
                lang = detect(u1["text"])
                if lang in ("it", "en"):
                    u1_lang = lang
            except Exception:
                pass

        # Whole-chat stats for meta__ columns
        all_ts = [m["create_time"] for m in linear if m["create_time"] is not None]
        n_turns_total = len(blocks)
        n_user_msgs   = sum(1 for b in blocks if b["role"] == "user")
        conv_create   = conversation.get("create_time")
        conv_duration = float(max(all_ts) - min(all_ts)) if len(all_ts) >= 2 else 0.0

        return {
            # --- Identity -------------------------------------------------------
            "conversation_id":          conv_id,
            "title":                    conversation.get("title") or "",
            "source_file":              source_file,
            # --- Text input (model input) ----------------------------------------
            "u1_text":                  u1["text"],
            "a1_text":                  a1["text"],
            # --- Label source (Phase 2 only — never a feature) ------------------
            "u2_text":                  u2["text"] if u2 else "",
            "has_u2":                   u2 is not None,
            # --- Features (all observable past A1) ------------------------------
            "feat__u1_len":             len(u1["text"]),
            "feat__a1_len":             len(a1["text"]),
            "feat__u1_lang":            u1_lang,
            "feat__hour_of_day":        hour_of_day,
            "feat__day_of_week":        day_of_week,
            "feat__model_slug":         model_slug,
            "feat__u1_has_attachment":  u1["has_dict_part"],
            "feat__a1_has_code":        a1["has_code"],
            "feat__a1_has_citations":   a1["has_citations"],
            # --- Meta (EDA / storytelling only) ---------------------------------
            "meta__n_turns_total":      n_turns_total,
            "meta__n_user_msgs":        n_user_msgs,
            "meta__conv_create_time":   float(conv_create) if conv_create else None,
            "meta__conv_duration_s":    conv_duration,
        }

    except Exception as e:
        logger.warning(
            f"Failed to extract row from conversation "
            f"{conversation.get('id', '?')!r}: {e}"
        )
        return None


# ---------------------------------------------------------------------------
# Anti-leakage helper
# ---------------------------------------------------------------------------

def get_model_view(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of df with only the columns safe for modeling:
      u1_text, a1_text, feat__*, label (if present)

    Excluded:
      - has_u2   : label-related proxy — almost perfectly correlated with the
                   Phase-2 target; including it would leak the label.
      - u2_text  : direct label source — always excluded.
      - meta__*  : EDA-only columns — must never enter training.
      - identity : conversation_id, source_file, title.

    'label' is kept only when present (Phase-2 target column). Callers are
    responsible for separating X (feat__* + text) from y (label).

    Call this before any train/test split.
    """
    keep = (
        ["u1_text", "a1_text"]
        + [c for c in df.columns if c.startswith("feat__")]
        + (["label"] if "label" in df.columns else [])
    )
    keep = [c for c in keep if c in df.columns]
    return df[keep].copy()
