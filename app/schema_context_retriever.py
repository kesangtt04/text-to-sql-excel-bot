"""Schema Context Retriever - unified retrieval for schema RAG + entity resolution.

This module provides the `retrieve_schema_context()` function that combines:
1. Schema chunk retrieval (columns, rules, entities via embedding similarity)
2. Entity value resolution (from entity_value_index with multi-tier matching)
3. Business rule retrieval

The output is a compact, structured context object that can be injected into
the LLM prompt without sending the entire table analysis.

Usage:
    ctx = retrieve_schema_context(
        question="So don hang Con Doi thang 3",
        table_name="sale_2026_sale_info"
    )
    # ctx["relevant_columns"], ctx["matched_entities"], ctx["business_rules"]
"""

import logging
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any

from dotenv import load_dotenv
load_dotenv()

from rapidfuzz import fuzz

from app.text_normalizer import normalize_for_search as _norm
from app.text_normalizer import compact_for_search as _compact

logger = logging.getLogger(__name__)

_USE_EMBEDDINGS = os.getenv("USE_OPENAI_EMBEDDINGS", "1").lower() in ("1", "true", "yes")


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class ResolvedEntity:
    """A resolved entity from the user's question."""
    entity_text: str       # Original text from question
    matched_value: str    # Value found in database
    matched_column: str   # Column where it was found
    semantic_role: str    # e.g. "brand", "category", "product"
    match_type: str       # "exact", "phrase", "fuzzy", "embedding"
    confidence: float     # 0-1
    normalized: str       # Normalized form of matched value


@dataclass
class RelevantColumn:
    """A schema column relevant to the question."""
    column_name: str
    semantic_role: str
    content: str           # Formatted description for prompt
    score: float           # Relevance score (0-1)
    reason: str            # Why this column is relevant


@dataclass
class SchemaContext:
    """Unified schema context for LLM prompt injection."""
    table_name: str
    schema_hash: str
    overview: str

    relevant_columns: list[RelevantColumn] = field(default_factory=list)
    matched_entities: list[ResolvedEntity] = field(default_factory=list)
    business_rules: list[str] = field(default_factory=list)
    entity_rules: list[str] = field(default_factory=list)

    # Metadata
    embed_available: bool = True
    rebuild_needed: bool = False
    warning: str = ""

    def to_dict(self) -> dict:
        return {
            "table_name": self.table_name,
            "schema_hash": self.schema_hash,
            "relevant_columns": [
                {
                    "column_name": c.column_name,
                    "semantic_role": c.semantic_role,
                    "content": c.content,
                    "score": round(c.score, 3),
                    "reason": c.reason,
                }
                for c in self.relevant_columns
            ],
            "matched_entities": [
                {
                    "entity_text": e.entity_text,
                    "matched_value": e.matched_value,
                    "matched_column": e.matched_column,
                    "semantic_role": e.semantic_role,
                    "match_type": e.match_type,
                    "confidence": round(e.confidence, 3),
                }
                for e in self.matched_entities
            ],
            "business_rules": self.business_rules,
            "entity_rules": self.entity_rules,
            "embed_available": self.embed_available,
            "rebuild_needed": self.rebuild_needed,
            "warning": self.warning,
        }

    def build_prompt_section(self) -> str:
        """Build a compact prompt section from this context."""
        lines = ["=== SCHEMA CONTEXT (RAG-retrieved) ==="]

        if self.rebuild_needed:
            lines.append(f"[!] Canh bao: {self.warning}")

        # Relevant columns
        if self.relevant_columns:
            lines.append("\nRELEVANT COLUMNS:")
            for col in self.relevant_columns:
                lines.append(f"- {col.column_name}: {col.content} (role={col.semantic_role}, score={col.score:.2f})")

        # Matched entities
        if self.matched_entities:
            lines.append("\nENTITY RESOLVER:")
            for e in self.matched_entities:
                lines.append(
                    f"- \"{e.entity_text}\" -> {e.matched_column} = '{e.matched_value}' "
                    f"(type={e.semantic_role}, conf={e.confidence:.2f})"
                )

        # Business rules
        if self.business_rules:
            lines.append("\nBUSINESS RULES:")
            for rule in self.business_rules:
                lines.append(f"- {rule}")

        # Entity rules
        if self.entity_rules:
            lines.append("\nENTITY FILTER RULES:")
            for rule in self.entity_rules:
                lines.append(f"- {rule}")

        return "\n".join(lines)


# ─── Main entry point ───────────────────────────────────────────────────────────

def retrieve_schema_context(
    question: str,
    table_name: str,
    top_k_columns: int = 8,
    top_k_rules: int = 5,
) -> SchemaContext:
    """Retrieve relevant schema context for a question using Schema RAG.

    This is the main function called before building the LLM prompt.
    It retrieves:
    1. Relevant columns (from schema chunk embeddings)
    2. Matched entities (from entity_value_index with multi-tier resolution)
    3. Relevant business rules (from rule chunk embeddings)

    Args:
        question: The user's question
        table_name: The current table name
        top_k_columns: Max columns to return
        top_k_rules: Max rules to return

    Returns:
        SchemaContext object with all retrieved information
    """
    from app import schema_rag_db as srag

    # Check if schema RAG is built
    all_chunks = srag.get_all_chunks(table_name)
    if not all_chunks:
        logger.warning(f"[SCHEMA_CTX] No schema chunks found for '{table_name}' — rebuild needed")
        return _build_empty_context(question, table_name, rebuild_needed=True)

    # Get schema hash
    stored_hash = srag.get_stored_hash(table_name) or "unknown"

    # Get table overview
    overview_text = ""
    overview_chunk = srag.get_table_overview(table_name)
    if overview_chunk:
        overview_text = overview_chunk.get("content", "")

    # Check if embeddings are available
    has_emb = _USE_EMBEDDINGS and bool(os.getenv("OPENAI_API_KEY"))
    if not has_emb:
        # Fallback: return all columns without scoring
        cols = _get_all_columns_fallback(table_name)
        rules = _get_all_rules_fallback(table_name)
        entities = _resolve_entities_fallback(question, table_name)
        return SchemaContext(
            table_name=table_name,
            schema_hash=stored_hash,
            overview=overview_text,
            relevant_columns=cols,
            matched_entities=entities,
            business_rules=rules,
            embed_available=False,
        )

    # ── Step 1: Retrieve relevant columns via embedding ─────────────────────
    q_emb = srag.compute_chunk_embedding(question)
    col_chunks = srag.retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["column_profile"],
        top_k=top_k_columns,
        min_score=0.25,
    )
    relevant_columns = _format_column_chunks(col_chunks, question)

    # Always include essential columns (order_id, date, status, total) if not already included
    essential_roles = {"order_id": "id", "date": "date", "revenue": "revenue", "quantity_sold": "quantity"}
    included_roles = {c.semantic_role for c in relevant_columns}
    for role_name, role_type in essential_roles.items():
        if role_type not in included_roles:
            # Find the chunk for this role
            for chunk in srag.get_chunks_by_type(table_name, "column_profile"):
                meta = chunk.get("metadata", {})
                if meta.get("role") == role_type:
                    rc = RelevantColumn(
                        column_name=meta.get("column_name", ""),
                        semantic_role=role_type,
                        content=chunk.get("content", ""),
                        score=0.5,
                        reason="Essential column for SQL generation",
                    )
                    # Insert at front if not duplicate
                    if rc.column_name and not any(c.column_name == rc.column_name for c in relevant_columns):
                        relevant_columns.insert(0, rc)
                    break

    # ── Step 2: Resolve entities from user question ───────────────────────────
    matched_entities = _resolve_entities_multi_tier(question, table_name)

    # ── Step 3: Retrieve relevant business rules via embedding ──────────────
    rule_chunks = srag.retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["business_rule"],
        top_k=top_k_rules,
        min_score=0.2,
    )
    business_rules = [c.get("content", "") for c in rule_chunks if c.get("content")]

    # Also get entity_group chunks for entity rules
    entity_chunks = srag.retrieve_chunks(
        table_name,
        q_emb,
        chunk_types=["entity_group"],
        top_k=5,
        min_score=0.2,
    )

    # Build entity filter rules from matched entities
    entity_rules = _build_entity_rules(matched_entities)

    return SchemaContext(
        table_name=table_name,
        schema_hash=stored_hash,
        overview=overview_text,
        relevant_columns=relevant_columns[:top_k_columns],
        matched_entities=matched_entities,
        business_rules=business_rules,
        entity_rules=entity_rules,
        embed_available=True,
    )


# ─── Entity resolution (multi-tier) ───────────────────────────────────────────

def _resolve_entities_multi_tier(
    question: str,
    table_name: str,
) -> list[ResolvedEntity]:
    """Resolve entities from the question using multi-tier matching.

    Tier 1: Exact normalized match
    Tier 2: Phrase match
    Tier 3: Fuzzy match (rapidfuzz)
    Tier 4: Embedding similarity (if available)

    Priority for column match:
    1. full_product (part_description) - longest match wins
    2. brand (brand_name) - exact/norm match
    3. category (leaf_category_name) - phrase match
    4. product_code (part_number) - exact match
    5. customer/salesperson
    """
    try:
        from app.entity_value_index_builder import load_entity_value_index
    except Exception:
        return []

    index = load_entity_value_index(table_name)
    if not index:
        return []

    # Extract potential entity tokens from question
    tokens = _extract_entity_tokens(question)
    if not tokens:
        return []

    # ── Filter out noise tokens ────────────────────────────────────────────────
    # Year numbers: "2026", "2025" etc. should NOT be resolved as entities
    YEAR_PATTERN = re.compile(r"^20\d{2}$")
    # Pure numbers that are too short to be meaningful IDs
    SHORT_NUMERIC = re.compile(r"^\d{1,4}$")

    tokens = [
        t for t in tokens
        if not YEAR_PATTERN.match(t["norm"])
        and not (SHORT_NUMERIC.match(t["norm"]) and not t.get("is_code"))
    ]

    resolved: list[ResolvedEntity] = []
    resolved_values: set[str] = set()  # Track already resolved values

    for token_info in tokens:
        raw_text = token_info["text"]
        token_norm = _norm(raw_text)
        token_compact = _compact(raw_text)

        best_match: ResolvedEntity | None = None
        best_score = 0.0

        # Try each column's value index
        for col_name, col_index in index.get("columns", {}).items():
            semantic_role = col_index.get("semantic_role", "unknown")
            values = col_index.get("values", [])

            # Skip if this column's role already matched
            already_matched_col = any(e.matched_column == col_name for e in resolved)
            if already_matched_col:
                continue

            for val_entry in values:
                raw_val = val_entry.get("raw", "")
                val_norm = val_entry.get("norm", "")
                val_compact = val_entry.get("compact", "")

                # Skip already resolved values
                if raw_val in resolved_values or val_norm in resolved_values:
                    continue

                # ── Tier 1: Exact normalized match ─────────────────────────────
                if val_norm == token_norm:
                    score = 0.98
                    match_type = "exact"

                # ── Tier 2: Phrase match ─────────────────────────────────────
                elif token_norm in val_norm or val_norm in token_norm:
                    # Longer match = better
                    longer = max(len(token_norm), len(val_norm))
                    shorter = min(len(token_norm), len(val_norm))
                    overlap = shorter / longer if longer > 0 else 0
                    score = 0.85 + overlap * 0.10
                    match_type = "phrase"

                # ── Tier 3: Fuzzy match ───────────────────────────────────────
                else:
                    token_score = fuzz.ratio(token_norm, val_norm) / 100.0
                    token_sort = fuzz.token_sort_ratio(token_norm, val_norm) / 100.0
                    compact_score = fuzz.ratio(token_compact, val_compact) / 100.0 if token_compact and val_compact else 0

                    fuzzy = max(token_score, token_sort * 0.96, compact_score * 0.92)
                    if fuzzy < 0.75:
                        continue

                    # Boost for full product phrases (they should be long)
                    if len(token_norm) >= 10 and fuzzy >= 0.80:
                        score = fuzzy + 0.05
                    else:
                        score = fuzzy
                    match_type = "fuzzy"

                # ── Role priority boost ────────────────────────────────────────
                # Full product descriptions: highest priority
                if semantic_role == "full_product" and len(token_norm) >= 10:
                    score *= 1.15
                # Brand names: boost exact matches
                elif semantic_role == "brand" and match_type in ("exact", "phrase"):
                    score *= 1.10

                score = min(score, 1.0)

                if score > best_score:
                    best_score = score
                    best_match = ResolvedEntity(
                        entity_text=raw_text,
                        matched_value=raw_val,
                        matched_column=col_name,
                        semantic_role=semantic_role,
                        match_type=match_type,
                        confidence=round(score, 3),
                        normalized=val_norm,
                    )

        if best_match and best_score >= 0.80:
            resolved.append(best_match)
            resolved_values.add(best_match.matched_value)
            resolved_values.add(best_match.normalized)
            logger.info(
                f"[ENTITY_RESOLVE] '{raw_text}' -> {best_match.matched_column}='{best_match.matched_value}' "
                f"(role={best_match.semantic_role}, type={best_match.match_type}, conf={best_score:.2f})"
            )

    # Deduplicate by matched_value
    seen = set()
    deduped = []
    for e in resolved:
        key = f"{e.matched_column}:{e.matched_value}"
        if key not in seen:
            seen.add(key)
            deduped.append(e)

    return deduped


def _extract_entity_tokens(question: str) -> list[dict]:
    """Extract potential entity tokens from a question.

    Returns list of {text, norm, compact, is_full_product, is_code} for each token.
    """
    import re

    # Normalize question
    q_norm = _norm(question)

    # Stopwords - words that are NOT entities
    stopwords = {
        "la", "cua", "co", "voi", "va", "trong", "theo", "moi",
        "bao", "tinh", "chi", "het", "tat", "ca", "cho", "toi",
        "xem", "hay", "hoi", "ve", "nam", "thang", "ngay",
        "khong", "dau", "ra", "di", "len", "xuong",
        "nao", "nhung", "cung", "nay", "khi", "neu",
        "thi", "sau", "truoc", "luc", "cach",
        "doanh thu", "san pham", "khach hang", "ban chay",
        "tong hop", "so sanh", "nhieu nhat", "it nhat",
        "top", "cac", "danh sach", "bao nhieu", "tong so",
        "theo", "tung", "quy", "nam", "tang", "giam",
        "don hang", "mua", "ban", "chi phi", "loi nhuan",
    }

    tokens = []

    # ── Full product phrases (potential long product descriptions) ──────────────
    # Pattern: sequences of 3+ words that could be product descriptions
    word_pattern = re.findall(r"[\w]+", q_norm)
    for i in range(len(word_pattern)):
        # Try longer phrases first (4, 5, 6... words), stop when too short
        for length in range(6, 1, -1):
            if i + length > len(word_pattern):
                continue
            phrase = " ".join(word_pattern[i:i + length])
            if len(phrase) < 5:
                continue
            words_in_phrase = phrase.split()
            non_stop = [w for w in words_in_phrase if w not in stopwords]
            if len(non_stop) < 2:
                continue

            # Skip phrases that start with ranking intent words
            # "top N" is ranking intent, not a product entity
            RANKING_INDICATORS = ["top", "so", "bao nhieu", "tong so", "danh sach", "chi phi", "loi nhuan", "nhieu nhat", "it nhat", "tang", "giam"]
            first_word = words_in_phrase[0] if words_in_phrase else ""
            if first_word in RANKING_INDICATORS:
                continue

            # Check for product-like patterns (contains brand, size, model, etc.)
            has_brand_hint = any(b in phrase for b in ["sata", "bosch", "makita", "con doi", "set co"])
            has_size = re.search(r"\d+\s*(kg|tan|lit|mm|ml)", phrase)
            has_model = re.search(r"\d{3,}[a-zA-Z]|\d{4,}", phrase)

            if has_brand_hint or has_size or has_model or len(phrase) >= 15:
                tokens.append({
                    "text": phrase,
                    "norm": phrase,
                    "compact": _compact(phrase),
                    "is_full_product": True,
                    "is_code": False,
                })
                break  # Stop at longest matching phrase

    # ── Individual strong tokens ─────────────────────────────────────────────
    # Brand-like tokens - only if they are meaningful standalone
    known_brands = ["sata", "bosch", "makita", "dewalt", "milwaukee", "stanley"]
    for brand in known_brands:
        if brand in q_norm:
            tokens.append({
                "text": brand,
                "norm": brand,
                "compact": brand,
                "is_full_product": False,
                "is_code": False,
            })

    # Category-like phrases (short, 2-word combos) - skip stopword-prefixed ones
    # Also skip any phrase that contains "top N" pattern (ranking intent)
    TOP_N_PATTERN = re.compile(r"^top\s*\d")
    for i in range(len(word_pattern) - 1):
        phrase2 = " ".join(word_pattern[i:i + 2])
        phrase3 = " ".join(word_pattern[i:i + 3]) if i + 2 < len(word_pattern) else ""

        # Skip any phrase containing "top N" pattern (ranking intent, not entity)
        def _has_top_n(ph: str) -> bool:
            return bool(TOP_N_PATTERN.search(ph.lower()))

        # Skip phrases that start with stopwords or intent words
        skip_prefixes = ["top", "hang", "mua", "ban", "san", "khach", "doanh", "so", "chi", "bao", "tong", "cac", "danh"]
        if phrase2 and phrase2 not in stopwords and phrase2 not in skip_prefixes and len(phrase2) >= 4 and not _has_top_n(phrase2):
            tokens.append({
                "text": phrase2,
                "norm": phrase2,
                "compact": _compact(phrase2),
                "is_full_product": False,
                "is_code": False,
            })

        if phrase3 and phrase3 not in stopwords and phrase3 not in skip_prefixes and len(phrase3) >= 5 and not _has_top_n(phrase3):
            tokens.append({
                "text": phrase3,
                "norm": phrase3,
                "compact": _compact(phrase3),
                "is_full_product": False,
                "is_code": False,
            })

    # Model codes (3+ digits, alphanumeric)
    for match in re.finditer(r"\b(\d{3,}[a-zA-Z]{0,3}|\d{4,})\b", question):
        code = match.group(1)
        if len(code) >= 4:
            tokens.append({
                "text": code,
                "norm": code.lower(),
                "compact": code.lower(),
                "is_full_product": False,
                "is_code": True,
            })

    # Deduplicate tokens by norm
    seen = set()
    deduped = []
    for t in tokens:
        if t["norm"] not in seen:
            seen.add(t["norm"])
            deduped.append(t)

    return deduped


def _build_entity_rules(entities: list[ResolvedEntity]) -> list[str]:
    """Build SQL filter rules from resolved entities."""
    rules = []

    # Group by column
    by_col: dict[str, list[ResolvedEntity]] = {}
    for e in entities:
        by_col.setdefault(e.matched_column, []).append(e)

    for col, ents in by_col.items():
        for e in ents:
            # Determine how to filter based on match type
            if e.match_type == "exact":
                # Exact match - use WHERE col = 'value'
                rule = f"Dung WHERE {col} = '{e.matched_value}' hoac {col}_norm = '{e.normalized}'"
            elif e.match_type == "phrase":
                # Phrase match - use LIKE
                rule = f"Dung WHERE {col}_norm LIKE '%{e.normalized}%'"
            else:
                # Fuzzy match - use LIKE with normalized
                rule = f"Dung WHERE {col}_norm LIKE '%{e.normalized}%'"

            rules.append(rule)

    return rules


# ─── Column chunk formatting ────────────────────────────────────────────────────

def _format_column_chunks(chunks: list[dict], question: str) -> list[RelevantColumn]:
    """Format schema chunks into RelevantColumn objects."""
    from app.text_normalizer import normalize_for_search as _qn

    q_norm = _qn(question)
    result = []

    for chunk in chunks:
        meta = chunk.get("metadata", {})
        col_name = meta.get("column_name", "")
        role = meta.get("role", "unknown")
        base_score = chunk.get("score", 0.3)
        content = chunk.get("content", "")

        # Boost score based on keyword overlap between question and column name
        # This helps when embedding similarity is similar across all columns
        q_words = set(q_norm.split())
        col_words = set(_qn(col_name).split())
        common = q_words & col_words

        # Semantic role match boost
        role_match = 0.0
        role_indicators = {
            "revenue": ["doanh thu", "thu", "ban", "tong", "nhieu", "it", "cao", "thap"],
            "quantity": ["so luong", "ban", "nhieu", "it", "tang", "giam"],
            "date": ["thang", "nam", "ngay", "thoi gian", "quy", "qua", "tung"],
            "order": ["don", "order", "hang"],
            "brand": ["brand", "thuong hieu", "hang"],
            "customer": ["khach hang", "mua", "cong ty", "to", "nhan"],
            "category": ["danh muc", "loai", "phan loai", "theo"],
            "product": ["san pham", "mat hang", "item", "ban chay", "ban nhieu"],
        }
        role_kws = role_indicators.get(role, [])
        role_overlap = sum(1 for kw in role_kws if kw in q_norm)
        role_match = min(0.25, role_overlap * 0.08)

        # Column name direct match boost
        col_match_boost = 0.0
        if common:
            col_match_boost = min(0.20, len(common) * 0.07)

        # Combined score: base embedding score + keyword boosts
        final_score = min(0.99, base_score + col_match_boost + role_match)

        if common:
            reason = f"Matched keywords: {', '.join(sorted(common))}"
        else:
            reason = f"Role={role}, boost={role_match:.2f}"

        # Simplify content for prompt
        lines = content.split("\n")
        simplified = []
        for line in lines:
            line = line.strip()
            if line.startswith("Cot "):
                simplified.append(line)
            elif any(kw in line.lower() for kw in ["meaning:", "dung de:", "vai tro"]):
                simplified.append(line)

        result.append(RelevantColumn(
            column_name=col_name,
            semantic_role=role,
            content=" | ".join(simplified[:3]) if simplified else content[:200],
            score=round(final_score, 3),
            reason=reason,
        ))

    # Sort by final score
    result.sort(key=lambda c: c.score, reverse=True)
    return result


# ─── Fallback (no embeddings) ──────────────────────────────────────────────────

def _get_all_columns_fallback(table_name: str) -> list[RelevantColumn]:
    """Return all column chunks without embedding scoring."""
    from app import schema_rag_db as srag

    chunks = srag.get_chunks_by_type(table_name, "column_profile")
    result = []
    for i, chunk in enumerate(chunks):
        meta = chunk.get("metadata", {})
        result.append(RelevantColumn(
            column_name=meta.get("column_name", ""),
            semantic_role=meta.get("role", "unknown"),
            content=chunk.get("content", "")[:200],
            score=0.5 - (i * 0.01),  # Slight ordering preference
            reason="No embedding available",
        ))
    return result


def _get_all_rules_fallback(table_name: str) -> list[str]:
    """Return all rule chunks without embedding scoring."""
    from app import schema_rag_db as srag

    chunks = srag.get_chunks_by_type(table_name, "business_rule")
    return [c.get("content", "") for c in chunks if c.get("content")]


def _resolve_entities_fallback(
    question: str,
    table_name: str,
) -> list[ResolvedEntity]:
    """Simple fuzzy fallback for entity resolution."""
    try:
        from app.entity_value_index_builder import load_entity_value_index
    except Exception:
        return []

    index = load_entity_value_index(table_name)
    if not index:
        return []

    tokens = _extract_entity_tokens(question)
    resolved = []

    for token_info in tokens:
        token_norm = token_info["norm"]
        best_score = 0.0
        best = None

        for col_name, col_index in index.get("columns", {}).items():
            semantic_role = col_index.get("semantic_role", "unknown")
            for val_entry in col_index.get("values", []):
                val_norm = val_entry.get("norm", "")
                val_raw = val_entry.get("raw", "")

                s = fuzz.token_sort_ratio(token_norm, val_norm) / 100.0
                if s > best_score and s >= 0.80:
                    best_score = s
                    best = ResolvedEntity(
                        entity_text=token_info["text"],
                        matched_value=val_raw,
                        matched_column=col_name,
                        semantic_role=semantic_role,
                        match_type="fuzzy",
                        confidence=round(s, 3),
                        normalized=val_norm,
                    )

        if best:
            resolved.append(best)

    return resolved


def _build_empty_context(
    question: str,
    table_name: str,
    rebuild_needed: bool = False,
) -> SchemaContext:
    """Build an empty context when schema RAG is not available."""
    warning = (
        f"Schema RAG chua duoc xay dung cho bang '{table_name}'. "
        "Can goi analyze-excel hoac rebuild schema RAG."
    ) if rebuild_needed else f"Khong tim thay schema chunks cho bang '{table_name}'."

    return SchemaContext(
        table_name=table_name,
        schema_hash="",
        overview="",
        rebuild_needed=rebuild_needed,
        warning=warning,
    )


# ─── Rebuild trigger ────────────────────────────────────────────────────────────

def rebuild_if_needed(table_name: str) -> dict[str, Any]:
    """Rebuild schema RAG chunks for a table if schema has changed.

    Called after table upload/re-analysis.
    """
    from app.table_registry import get_table_schema
    from app import schema_rag_db as srag

    schema = get_table_schema(table_name)
    if not schema:
        return {"success": False, "reason": "No schema found"}

    # Entity index meta is injected by needs_rebuild() automatically
    if not srag.needs_rebuild(table_name, schema):
        return {"success": True, "action": "skipped", "reason": "Schema unchanged"}

    # Build new chunks
    counts = srag.build_and_save_chunks(schema)
    return {
        "success": True,
        "action": "rebuilt",
        "counts": counts,
    }
