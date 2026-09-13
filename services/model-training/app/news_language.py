from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
from pymongo import ASCENDING, MongoClient
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import FeatureUnion

from .config import Settings
from .schemas import (
    NewsLanguagePrediction,
    NewsLanguagePredictRequest,
    NewsLanguageTrainRequest,
    NewsLanguageTrainResult,
)


TRACKED_SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "DJIUSD")
CORE_TASKS = ("event_type", "impact_level", "currency", "tone")
ARTIFACT_SCHEMA_VERSION = "multilingual-news-understanding-v2"
OUTPUT_SCHEMA_VERSION = "news-language-structured-v2"
ALGORITHM_NAME = "hybrid_multilingual_minilm_char_word_v2"
DEFAULT_MULTILINGUAL_ENCODER = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
TRUSTED_TEACHERS = frozenset({"ARVAN", "MANUAL"})
PROVIDER_SELECTION_PRIORITY = {
    # Human-reviewed labels must survive a later automatic re-analysis.
    "MANUAL": 3,
    "ARVAN": 2,
    "LOCAL_RULES": 1,
}


def _prefer_news_analysis(
    previous: dict[str, Any] | None,
    candidate: dict[str, Any],
) -> bool:
    if previous is None:
        return True
    provider = _clean_text(
        candidate.get("modelProvider") or "UNKNOWN",
        80,
    ).upper()
    previous_provider = _clean_text(
        previous.get("modelProvider") or "UNKNOWN",
        80,
    ).upper()
    return PROVIDER_SELECTION_PRIORITY.get(
        provider,
        0,
    ) >= PROVIDER_SELECTION_PRIORITY.get(previous_provider, 0)


PROVIDER_WEIGHTS = {
    "ARVAN": 1.0,
    "MANUAL": 1.0,
    "LOCAL_RULES": 0.25,
}
_MODEL_CACHE_LOCK = RLock()
_MODEL_CACHE: tuple[str, dict[str, Any]] | None = None
_ENCODER_CACHE_LOCK = RLock()
_ENCODER_CACHE: dict[str, tuple[Any, Any, Any, str]] = {}
_TEXT_EMBEDDING_CACHE: dict[tuple[str, str], np.ndarray] = {}


@dataclass(frozen=True)
class NewsLanguageRow:
    news_id: str
    available_at: datetime
    raw_text: str
    farsi_text: str | None
    labels: dict[str, str]
    affected_symbols: tuple[str, ...]
    provider: str
    lineage: str
    content_hash: str = ""
    source_language: str = "unknown"


_PERSIAN_DIGITS = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬",
    "01234567890123456789.,",
)

_EVENT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "central_bank",
        (
            r"\bfomc\b",
            r"\bfederal reserve\b",
            r"\bthe fed\b",
            r"\bfed\b",
            r"\becb\b",
            r"\bboe\b",
            r"\bboj\b",
            r"\bpbo[cC]\b",
            r"\brba\b",
            r"\brbnz\b",
            r"\bsnb\b",
            r"\bboc\b",
            r"\bcentral bank\b",
            r"\bmonetary policy\b",
            r"\binterest rates?\b",
            r"فدرال رزرو",
            r"بانک مرکزی",
            r"سیاست پولی",
            r"نرخ بهره",
        ),
    ),
    (
        "inflation",
        (
            r"\bcpi\b",
            r"\bpce\b",
            r"\bconsumer prices?\b",
            r"\bproducer prices?\b",
            r"\binflation\b",
            r"تورم",
            r"شاخص قیمت مصرف",
            r"شاخص قیمت تولید",
        ),
    ),
    (
        "labor_market",
        (
            r"\bnonfarm\b",
            r"\bnfp\b",
            r"\bpayrolls?\b",
            r"\bunemployment\b",
            r"\bjobless claims?\b",
            r"\bemployment\b",
            r"\bwage growth\b",
            r"بازار کار",
            r"اشتغال",
            r"بیکاری",
            r"دستمزد",
        ),
    ),
    (
        "growth",
        (
            r"\bgdp\b",
            r"\bgross domestic product\b",
            r"\beconomic growth\b",
            r"تولید ناخالص",
            r"رشد اقتصادی",
        ),
    ),
    (
        "activity",
        (
            r"\bpmi\b",
            r"\bism\b",
            r"\bindustrial production\b",
            r"\bmanufacturing\b",
            r"\bservices activity\b",
            r"تولید صنعتی",
            r"فعالیت تولیدی",
            r"شاخص مدیران خرید",
        ),
    ),
    (
        "consumption",
        (
            r"\bretail sales?\b",
            r"\bconsumer spending\b",
            r"\bconsumer confidence\b",
            r"خرده فروشی",
            r"هزینه مصرف",
            r"اعتماد مصرف",
        ),
    ),
    (
        "trade",
        (
            r"\btrade balance\b",
            r"\bcurrent account\b",
            r"\bexports?\b",
            r"\bimports?\b",
            r"تراز تجاری",
            r"صادرات",
            r"واردات",
        ),
    ),
    (
        "housing",
        (
            r"\bhousing starts?\b",
            r"\bhome sales?\b",
            r"\bbuilding permits?\b",
            r"\bmortgage\b",
            r"مسکن",
            r"مجوز ساخت",
            r"وام مسکن",
        ),
    ),
    (
        "fiscal",
        (
            r"\bfiscal\b",
            r"\bbudget\b",
            r"\bgovernment spending\b",
            r"\bdebt ceiling\b",
            r"بودجه",
            r"سیاست مالی",
            r"بدهی دولت",
        ),
    ),
    (
        "geopolitical",
        (
            r"\bwar\b",
            r"\bconflict\b",
            r"\bsanctions?\b",
            r"\bceasefire\b",
            r"\bgeopolitical\b",
            r"\bmissile\b",
            r"جنگ",
            r"تحریم",
            r"آتش بس",
            r"ژئوپلیتیک",
            r"درگیری",
        ),
    ),
    (
        "commodity",
        (
            r"\bgold\b",
            r"\bbullion\b",
            r"\boil\b",
            r"\bcrude\b",
            r"\bopec\b",
            r"\bcommodity\b",
            r"طلا",
            r"نفت",
            r"کالا",
        ),
    ),
    (
        "corporate_market",
        (
            r"\bearnings\b",
            r"\bcompany\b",
            r"\bstocks?\b",
            r"\bequit(?:y|ies)\b",
            r"سهام",
            r"شرکت",
            r"درآمد شرکت",
        ),
    ),
)

_ENTITY_PATTERNS: dict[str, tuple[str, tuple[str, ...]]] = {
    "USD": (
        "US",
        (
            r"\busd\b",
            r"\bu\.?s\.? dollar\b",
            r"\bunited states\b",
            r"\bu\.?s\.?\b",
            r"\bfederal reserve\b",
            r"\bthe fed\b",
            r"\bfed\b",
            r"\bfomc\b",
            r"دلار(?: آمریکا)?",
            r"ایالات متحده",
            r"آمریکا",
            r"فدرال رزرو",
        ),
    ),
    "EUR": (
        "EU",
        (
            r"\beur\b",
            r"\beuro(?:zone| area)?\b",
            r"\beuropean central bank\b",
            r"\becb\b",
            r"یورو",
            r"منطقه یورو",
            r"بانک مرکزی اروپا",
        ),
    ),
    "GBP": (
        "GB",
        (
            r"\bgbp\b",
            r"\bpound sterling\b",
            r"\bsterling\b",
            r"\bunited kingdom\b",
            r"\bu\.?k\.?\b",
            r"\bbank of england\b",
            r"\bboe\b",
            r"پوند",
            r"بریتانیا",
            r"بانک انگلستان",
        ),
    ),
    "JPY": (
        "JP",
        (
            r"\bjpy\b",
            r"\bjapanese yen\b",
            r"\bjapan\b",
            r"\bbank of japan\b",
            r"\bboj\b",
            r"(?<!\w)ین(?!\w)",
            r"ژاپن",
            r"بانک ژاپن",
        ),
    ),
    "XAU": (
        "GLOBAL",
        (
            r"\bxau(?:usd)?\b",
            r"\bgold\b",
            r"\bbullion\b",
            r"طلا",
        ),
    ),
    "CNY": (
        "CN",
        (
            r"\bcny\b",
            r"\byuan\b",
            r"\bchina\b",
            r"\bpbo[cC]\b",
            r"یوان",
            r"چین",
        ),
    ),
    "CAD": (
        "CA",
        (
            r"\bcad\b",
            r"\bcanadian dollar\b",
            r"\bcanada\b",
            r"\bbank of canada\b",
            r"دلار کانادا",
            r"کانادا",
        ),
    ),
    "AUD": (
        "AU",
        (
            r"\baud\b",
            r"\baustralian dollar\b",
            r"\baustralia\b",
            r"\brba\b",
            r"دلار استرالیا",
            r"استرالیا",
        ),
    ),
    "NZD": (
        "NZ",
        (
            r"\bnzd\b",
            r"\bnew zealand\b",
            r"\brbnz\b",
            r"نیوزیلند",
        ),
    ),
    "CHF": (
        "CH",
        (
            r"\bchf\b",
            r"\bswiss franc\b",
            r"\bswitzerland\b",
            r"\bsnb\b",
            r"فرانک سوئیس",
            r"سوئیس",
        ),
    ),
}

_CENTRAL_BANK_PATTERNS: dict[str, tuple[str, ...]] = {
    "FED": (
        r"\bfederal reserve\b",
        r"\bthe fed\b",
        r"\bfed\b",
        r"\bfomc\b",
        r"فدرال رزرو",
    ),
    "ECB": (r"\beuropean central bank\b", r"\becb\b", r"بانک مرکزی اروپا"),
    "BOE": (r"\bbank of england\b", r"\bboe\b", r"بانک انگلستان"),
    "BOJ": (r"\bbank of japan\b", r"\bboj\b", r"بانک ژاپن"),
    "PBOC": (r"\bpeople'?s bank of china\b", r"\bpboc\b", r"بانک مرکزی چین"),
    "BOC": (r"\bbank of canada\b", r"\bboc\b", r"بانک مرکزی کانادا"),
    "RBA": (r"\breserve bank of australia\b", r"\brba\b", r"بانک مرکزی استرالیا"),
    "RBNZ": (r"\breserve bank of new zealand\b", r"\brbnz\b", r"بانک مرکزی نیوزیلند"),
    "SNB": (r"\bswiss national bank\b", r"\bsnb\b", r"بانک ملی سوئیس"),
}


def _clean_text(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _semantic_text(value: Any) -> str:
    return (
        _clean_text(value, 40_000)
        .translate(_PERSIAN_DIGITS)
        .replace("٪", "%")
        .replace("ي", "ی")
        .replace("ك", "ک")
        .lower()
    )


def _matches_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _extract_entities(text: str) -> tuple[list[str], list[str], list[str]]:
    currencies: list[str] = []
    countries: list[str] = []
    for currency, (country, patterns) in _ENTITY_PATTERNS.items():
        if not _matches_any(text, patterns):
            continue
        currencies.append(currency)
        if country not in countries:
            countries.append(country)
    central_banks = [
        bank
        for bank, patterns in _CENTRAL_BANK_PATTERNS.items()
        if _matches_any(text, patterns)
    ]
    return currencies, countries, central_banks


def _extract_event_family(text: str) -> tuple[str, float]:
    matched: list[tuple[str, int]] = []
    for family, patterns in _EVENT_PATTERNS:
        score = sum(
            1
            for pattern in patterns
            if re.search(pattern, text, flags=re.IGNORECASE)
        )
        if score:
            matched.append((family, score))
    if not matched:
        market_patterns = (
            r"\bforex\b",
            r"\bcurrenc(?:y|ies)\b",
            r"\bmarkets?\b",
            r"\btrading\b",
            r"\bprice\b",
            r"فارکس",
            r"بازار",
            r"قیمت",
        )
        return (
            ("market_news", 0.55)
            if _matches_any(text, market_patterns)
            else ("other", 0.20)
        )
    matched.sort(key=lambda item: (-item[1], next(
        index
        for index, (family, _) in enumerate(_EVENT_PATTERNS)
        if family == item[0]
    )))
    best_family, best_score = matched[0]
    confidence = min(0.98, 0.70 + 0.08 * (best_score - 1))
    if len(matched) > 1 and matched[1][1] == best_score:
        confidence = min(confidence, 0.68)
    return best_family, confidence


def _broad_event_type(event_family: str) -> str:
    if event_family in {
        "growth",
        "activity",
        "consumption",
        "trade",
        "housing",
        "fiscal",
    }:
        return "economic_activity"
    if event_family in {
        "central_bank",
        "inflation",
        "labor_market",
        "geopolitical",
        "commodity",
        "corporate_market",
        "market_news",
    }:
        return event_family
    return "other"


def _extract_event_phase(text: str) -> str:
    if _matches_any(
        text,
        (
            r"\brevis(?:ed|ion)\b",
            r"\bupdated from\b",
            r"بازبینی",
            r"اصلاح شد",
        ),
    ):
        return "revised"
    if _matches_any(
        text,
        (
            r"\bactual\b",
            r"\breleased\b",
            r"\bdata (?:showed|shows)\b",
            r"\bcame in\b",
            r"\breported\b",
            r"\bannounced\b",
            r"منتشر شد",
            r"اعلام شد",
            r"رقم واقعی",
        ),
    ):
        return "released"
    if _matches_any(
        text,
        (
            r"\bahead of\b",
            r"\bpreview\b",
            r"\bexpected\b",
            r"\bconsensus\b",
            r"\bforecast\b",
            r"\bdue (?:today|tomorrow|on|at)\b",
            r"پیش از انتشار",
            r"پیش بینی",
            r"انتظار می رود",
        ),
    ):
        return "pre_release"
    if _matches_any(
        text,
        (
            r"\bscheduled\b",
            r"\bcalendar\b",
            r"\bwill release\b",
            r"زمان بندی",
            r"تقویم",
            r"منتشر خواهد",
        ),
    ):
        return "scheduled"
    if _matches_any(
        text,
        (
            r"\bsaid\b",
            r"\bsays\b",
            r"\bremarks?\b",
            r"\bspeech\b",
            r"\btestimony\b",
            r"\bminutes\b",
            r"گفت",
            r"سخنرانی",
            r"اظهارات",
            r"صورت جلسه",
        ),
    ):
        return "commentary"
    return "unknown"


def _extract_time_horizon(text: str) -> str:
    if _matches_any(
        text,
        (
            r"\blong[- ]term\b",
            r"\bstructural\b",
            r"\bcoming (?:months|years)\b",
            r"\bnext (?:quarter|year)\b",
            r"بلندمدت",
            r"ماه های آینده",
            r"سال آینده",
        ),
    ):
        return "structural"
    if _matches_any(
        text,
        (
            r"\bthis week\b",
            r"\bnext week\b",
            r"\bcoming days\b",
            r"\bseveral days\b",
            r"این هفته",
            r"هفته آینده",
            r"روزهای آینده",
        ),
    ):
        return "multiday"
    if _matches_any(
        text,
        (
            r"\btoday\b",
            r"\btonight\b",
            r"\bthis session\b",
            r"\bintraday\b",
            r"امروز",
            r"امشب",
            r"جلسه معاملاتی",
        ),
    ):
        return "intraday"
    if _matches_any(
        text,
        (
            r"\bbreaking\b",
            r"\bjust (?:in|released|announced)\b",
            r"\bimmediate(?:ly)?\b",
            r"\bnow\b",
            r"فوری",
            r"هم اکنون",
            r"تازه منتشر",
        ),
    ):
        return "immediate"
    return "unknown"


def _extract_stance(text: str) -> tuple[str, list[str]]:
    hawkish = _matches_any(
        text,
        (
            r"\bhawkish\b",
            r"\bhigher for longer\b",
            r"\brate hikes?\b",
            r"\brais(?:e|ed|ing) rates?\b",
            r"\btighten(?:ing)?\b",
            r"\binflation remains (?:high|persistent)\b",
            r"انقباضی",
            r"افزایش نرخ بهره",
            r"نرخ بهره.{0,30}افزایش",
            r"نرخ های بالاتر",
            r"تورم ماندگار",
        ),
    )
    dovish = _matches_any(
        text,
        (
            r"\bdovish\b",
            r"\brate cuts?\b",
            r"\bcut(?:s|ting)? rates?\b",
            r"\blower(?:ed|ing)? rates?\b",
            r"\bmonetary eas(?:e|ed|ing)\b",
            r"\beasing (?:cycle|policy|bias)\b",
            r"\baccommodative\b",
            r"انبساطی",
            r"کاهش نرخ بهره",
            r"نرخ بهره.{0,30}کاهش",
            r"تسهیل پولی",
        ),
    )
    if hawkish and dovish:
        return "mixed", ["CONFLICTING_STANCE_LANGUAGE"]
    if hawkish:
        return "hawkish", []
    if dovish:
        return "dovish", []
    if _matches_any(
        text,
        (
            r"\bunchanged\b",
            r"\bheld rates?\b",
            r"\bneutral\b",
            r"بدون تغییر",
            r"خنثی",
        ),
    ):
        return "neutral", []
    return "unknown", []


def _extract_risk_sentiment(text: str) -> tuple[str, list[str]]:
    risk_off = _matches_any(
        text,
        (
            r"\brisk[- ]off\b",
            r"\bflight to safety\b",
            r"\bsafe[- ]haven demand\b",
            r"\bmarket sell[- ]off\b",
            r"\bescalat(?:e|ed|ion)\b",
            r"\bwar\b",
            r"ریسک گریزی",
            r"پناهگاه امن",
            r"تشدید تنش",
            r"جنگ",
        ),
    )
    risk_on = _matches_any(
        text,
        (
            r"\brisk[- ]on\b",
            r"\brisk appetite\b",
            r"\brelief rally\b",
            r"\beasing tensions\b",
            r"\bceasefire\b",
            r"\bsoft landing\b",
            r"ریسک پذیری",
            r"کاهش تنش",
            r"آتش بس",
            r"فرود نرم",
        ),
    )
    if risk_off and risk_on:
        return "unknown", ["CONFLICTING_RISK_SENTIMENT_LANGUAGE"]
    if risk_off:
        return "risk_off", []
    if risk_on:
        return "risk_on", []
    if _matches_any(text, (r"\brisk sentiment (?:was|is) neutral\b", r"ریسک خنثی")):
        return "neutral", []
    return "unknown", []


_NUMBER_TOKEN = (
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"\s*[kmbt]?\s*"
    r"(?:%|percent(?:age)?|درصد|bp|bps|basis points?|"
    r"واحد پایه|points?|پوینت|\$|usd|eur|gbp|jpy)?"
)
_NUMBER = (
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<scale>[kmbt])?\s*"
    r"(?P<unit>%|percent(?:age)?|درصد|bp|bps|basis points?|"
    r"واحد پایه|points?|پوینت|\$|usd|eur|gbp|jpy)?"
)


def _number_value(match: re.Match[str]) -> tuple[float, str, str]:
    number = float(match.group("number").replace(",", ""))
    scale = str(match.groupdict().get("scale") or "").lower()
    unit_raw = str(match.groupdict().get("unit") or "").lower()
    scale_factor = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0, "t": 1_000_000_000_000.0}.get(
        scale,
        1.0,
    )
    unit = "unknown"
    if "%" in unit_raw or "percent" in unit_raw or "درصد" in unit_raw:
        unit = "percent"
    elif unit_raw in {"bp", "bps"} or "basis" in unit_raw or "واحد پایه" in unit_raw:
        unit = "basis_points"
    elif unit_raw in {"$", "usd", "eur", "gbp", "jpy"}:
        unit = "currency"
    elif scale:
        unit = "count"
    raw_value = "".join(
        (
            str(match.group("number") or ""),
            str(match.groupdict().get("scale") or ""),
            str(match.groupdict().get("unit") or ""),
        )
    ).strip()
    return number * scale_factor, unit, raw_value


def _extract_numeric_claims(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    role_patterns: tuple[tuple[str, str], ...] = (
        ("actual", r"actual|reported|رقم واقعی|واقعی"),
        ("forecast", r"forecast|consensus|expected|estimate|پیش\s*بینی|انتظار"),
        ("previous", r"previous|prior|last reading|قبلی"),
        ("revised", r"revised|revision|بازبینی|اصلاح(?:\s*شده)?"),
        ("target", r"target|هدف"),
    )
    claims: list[dict[str, Any]] = []
    claim_keys: set[tuple[str, float, str]] = set()

    def append_claim(
        role: str,
        number_match: re.Match[str],
        *,
        direction: str = "unknown",
    ) -> None:
        value, unit, raw_value = _number_value(number_match)
        key = (role, round(value, 12), unit)
        if key in claim_keys or not math.isfinite(value):
            return
        claim_keys.add(key)
        claims.append(
            {
                "role": role,
                "raw_value": raw_value,
                "value": value,
                "unit": unit,
                "direction": direction,
                "comparison": "unknown",
                "_start": number_match.start(),
            }
        )

    for role, label in role_patterns:
        expression = re.compile(
            rf"(?:{label})\s*(?:was|is|at|of|:|=|را|به)?\s*{_NUMBER}",
            flags=re.IGNORECASE,
        )
        for match in expression.finditer(text):
            append_claim(role, match)
        # Releases are commonly written both as ``actual 3.2%`` and as
        # ``3.2% actual``. Requiring the role label to remain adjacent keeps
        # this reverse form from assigning unrelated nearby figures.
        reverse_expression = re.compile(
            rf"{_NUMBER}\s*(?:was|is|at|of|:|=)?\s*(?:{label})",
            flags=re.IGNORECASE,
        )
        for match in reverse_expression.finditer(text):
            append_claim(role, match)

    versus = re.compile(
        rf"{_NUMBER_TOKEN}\s*(?:vs\.?|versus|against|در\s*برابر|مقابل)\s*"
        rf"{_NUMBER_TOKEN}",
        flags=re.IGNORECASE,
    )
    for match in versus.finditer(text):
        # ``re`` cannot expose two groups with identical names, so parse each
        # side independently from the matched span.
        parts = re.split(
            r"\s*(?:vs\.?|versus|against|در\s*برابر|مقابل)\s*",
            match.group(0),
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        if len(parts) != 2:
            continue
        first = re.search(_NUMBER, parts[0], flags=re.IGNORECASE)
        second = re.search(_NUMBER, parts[1], flags=re.IGNORECASE)
        if first is None or second is None:
            continue
        first_start = match.start() + first.start()
        second_start = match.start() + len(parts[0]) + (
            len(match.group(0)) - len(parts[0]) - len(parts[1])
        ) + second.start()
        first_proxy = re.search(_NUMBER, text[first_start:], flags=re.IGNORECASE)
        second_proxy = re.search(_NUMBER, text[second_start:], flags=re.IGNORECASE)
        if first_proxy is not None:
            append_claim("actual", first_proxy)
        if second_proxy is not None:
            append_claim("forecast", second_proxy)

    change_expression = re.compile(
        rf"(?P<verb>hike(?:d|s)?|rais(?:e|ed|es|ing)|increase(?:d|s)?|"
        rf"cut(?:s|ting)?|lower(?:ed|s|ing)?|decrease(?:d|s)?|"
        rf"افزایش|بالا برد|کاهش|پایین آورد)"
        rf"[\w\s‌-]{{0,40}}?(?:by|از|به|حدود)?\s*{_NUMBER}",
        flags=re.IGNORECASE,
    )
    for match in change_expression.finditer(text):
        verb = str(match.group("verb")).lower()
        direction = (
            "down"
            if _matches_any(
                verb,
                (r"cut", r"lower", r"decrease", r"کاهش", r"پایین"),
            )
            else "up"
        )
        append_claim("change", match, direction=direction)

    reverse_change_expression = re.compile(
        rf"{_NUMBER}[\w\s‌-]{{0,30}}?"
        rf"(?P<verb>hike(?:d|s)?|rais(?:e|ed|es|ing)|increase(?:d|s)?|"
        rf"cut(?:s|ting)?|lower(?:ed|s|ing)?|decrease(?:d|s)?|"
        rf"افزایش|بالا برد|کاهش|پایین آورد)",
        flags=re.IGNORECASE,
    )
    for match in reverse_change_expression.finditer(text):
        verb = str(match.group("verb")).lower()
        direction = (
            "down"
            if _matches_any(
                verb,
                (r"cut", r"lower", r"decrease", r"کاهش", r"پایین"),
            )
            else "up"
        )
        append_claim("change", match, direction=direction)

    actual = next((claim for claim in claims if claim["role"] == "actual"), None)
    forecast = next((claim for claim in claims if claim["role"] == "forecast"), None)
    if actual and forecast and actual["unit"] == forecast["unit"]:
        delta = float(actual["value"]) - float(forecast["value"])
        tolerance = max(1e-9, abs(float(forecast["value"])) * 1e-6)
        actual["comparison"] = (
            "in_line"
            if abs(delta) <= tolerance
            else "above_forecast"
            if delta > 0
            else "below_forecast"
        )
        forecast["comparison"] = "not_applicable"

    claims.sort(key=lambda claim: (int(claim["_start"]), str(claim["role"])))
    flags: list[str] = []
    role_counts: dict[str, int] = {}
    for claim in claims:
        role_counts[str(claim["role"])] = role_counts.get(str(claim["role"]), 0) + 1
        claim.pop("_start", None)
    if any(count > 1 for role, count in role_counts.items() if role != "change"):
        flags.append("MULTIPLE_VALUES_FOR_SAME_ROLE")
    return claims[:12], flags


def _uncertainty_flags(text: str, source: str) -> list[str]:
    flags: list[str] = []
    checks: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "RUMOR_OR_UNCONFIRMED",
            (
                r"\brumou?r\b",
                r"\bunconfirmed\b",
                r"\breportedly\b",
                r"شایعه",
                r"تایید نشده",
            ),
        ),
        (
            "CONDITIONAL_LANGUAGE",
            (
                r"\bif\b",
                r"\bcould\b",
                r"\bmight\b",
                r"\bmay\b",
                r"اگر",
                r"ممکن است",
                r"احتمال",
            ),
        ),
        (
            "PRELIMINARY_OR_ESTIMATE",
            (
                r"\bpreliminary\b",
                r"\bestimate\b",
                r"\bflash\b",
                r"مقدماتی",
                r"برآورد",
            ),
        ),
        (
            "REVISION_LANGUAGE",
            (
                r"\brevis(?:ed|ion)\b",
                r"بازبینی",
                r"اصلاح شد",
            ),
        ),
        (
            "NEGATION_PRESENT",
            (
                r"\bnot\b",
                r"\bno longer\b",
                r"\bwithout\b",
                r"نیست",
                r"نشد",
                r"بدون",
            ),
        ),
        (
            "CONFLICT_LANGUAGE",
            (
                r"\bhowever\b",
                r"\bbut\b",
                r"\bwhile\b",
                r"\bconflicting\b",
                r"اما",
                r"با این حال",
                r"متناقض",
            ),
        ),
    )
    for flag, patterns in checks:
        if _matches_any(text, patterns):
            flags.append(flag)
    if not _clean_text(source, 200) or _clean_text(source, 200).upper() == "UNKNOWN":
        flags.append("SOURCE_UNKNOWN")
    return flags


def _symbols_from_currencies(
    currencies: Iterable[str],
    event_family: str,
) -> list[str]:
    currency_set = set(currencies)
    symbols: list[str] = []
    mapping = {
        "USD": TRACKED_SYMBOLS,
        "EUR": ("EURUSD",),
        "GBP": ("GBPUSD",),
        "JPY": ("USDJPY",),
        "XAU": ("XAUUSD",),
    }
    for currency in currency_set:
        for symbol in mapping.get(currency, ()):
            if symbol not in symbols:
                symbols.append(symbol)
    if event_family == "geopolitical" and "XAUUSD" not in symbols:
        symbols.append("XAUUSD")
    return symbols


def _add_explicit_index_symbols(symbols: list[str], text: str) -> list[str]:
    output = list(symbols)
    if _matches_any(
        text,
        (
            r"\bdow jones\b",
            r"\bdjia\b",
            r"\bdjiusd\b",
            r"\bwall street\b",
            r"\bu\.?s\.? stocks?\b",
        ),
    ) and "DJIUSD" not in output:
        output.append("DJIUSD")
    return output


def _structured_understanding(
    title: str,
    body: str,
    source: str,
) -> dict[str, Any]:
    text = _semantic_text(f"{title} [SEP] {body}")
    currencies, countries, central_banks = _extract_entities(text)
    event_family, event_confidence = _extract_event_family(text)
    event_phase = _extract_event_phase(text)
    time_horizon = _extract_time_horizon(text)
    stance, stance_flags = _extract_stance(text)
    risk_sentiment, risk_flags = _extract_risk_sentiment(text)
    numeric_claims, numeric_flags = _extract_numeric_claims(text)
    uncertainty = _uncertainty_flags(text, source)
    quality_flags = [*stance_flags, *risk_flags, *numeric_flags]
    if event_family == "other":
        quality_flags.append("NO_RECOGNIZED_EVENT")
    if not currencies and event_family not in {"geopolitical", "market_news"}:
        quality_flags.append("NO_RECOGNIZED_MARKET_ENTITY")
    if event_phase == "released" and not numeric_claims and event_family in {
        "inflation",
        "labor_market",
        "growth",
        "activity",
        "consumption",
        "trade",
        "housing",
    }:
        quality_flags.append("RELEASE_WITHOUT_EXTRACTED_NUMERIC_VALUE")
    evidence = [
        event_family != "other",
        bool(currencies or central_banks),
        bool(numeric_claims),
        event_phase != "unknown",
        stance != "unknown" or risk_sentiment != "unknown",
    ]
    structured_confidence = min(
        0.98,
        max(
            0.10,
            0.25 * event_confidence
            + 0.20 * float(evidence[1])
            + 0.20 * float(evidence[2])
            + 0.15 * float(evidence[3])
            + 0.10 * float(evidence[4])
            + 0.10 * float(bool(title.strip())),
        ),
    )
    if "RUMOR_OR_UNCONFIRMED" in uncertainty:
        structured_confidence = min(structured_confidence, 0.55)
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "event_family": event_family,
        "event_confidence": event_confidence,
        "currencies": currencies,
        "countries": countries,
        "central_banks": central_banks,
        "event_phase": event_phase,
        "time_horizon": time_horizon,
        "stance": stance,
        "risk_sentiment": risk_sentiment,
        "numeric_claims": numeric_claims,
        "uncertainty_flags": uncertainty,
        "quality_flags": quality_flags,
        "affected_symbols": _add_explicit_index_symbols(
            _symbols_from_currencies(currencies, event_family),
            text,
        ),
        "structured_confidence": structured_confidence,
    }


def _canonical_event_type(value: Any) -> str:
    raw = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    if any(term in raw for term in ("central_bank", "interest_rate", "rate_decision", "monetary")):
        return "central_bank"
    if any(term in raw for term in ("inflation", "cpi", "pce", "cost_of_living")):
        return "inflation"
    if any(term in raw for term in ("labor", "employment", "payroll", "jobs", "unemployment")):
        return "labor_market"
    if any(term in raw for term in ("gdp", "economic_activity", "retail", "pmi", "growth")):
        return "economic_activity"
    if any(term in raw for term in ("geopolit", "war", "sanction", "conflict")):
        return "geopolitical"
    if any(term in raw for term in ("commodity", "gold", "oil", "bullion")):
        return "commodity"
    if any(term in raw for term in ("company", "corporate", "equity")):
        return "corporate_market"
    if any(term in raw for term in ("market", "technical", "price", "fx_")):
        return "market_news"
    return "other"


def _canonical_impact(value: Any) -> str:
    raw = str(value or "").lower().strip()
    return raw if raw in {"low", "medium", "high"} else "low"


def _canonical_currency(value: Any) -> str:
    raw = str(value or "").upper().strip()
    if raw in {"USD", "EUR", "GBP", "JPY", "XAU"}:
        return raw
    return "NONE"


def _canonical_tone(value: Any) -> str:
    raw = str(value or "").lower().strip()
    if raw in {"bullish", "hawkish", "positive"}:
        return "positive"
    if raw in {"bearish", "dovish", "negative"}:
        return "negative"
    if raw == "mixed":
        return "mixed"
    if raw == "neutral":
        return "neutral"
    return "unknown"


def _aware_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _latest_analyses(
    database: Any,
    maximum: int,
    *,
    as_of: datetime | None = None,
) -> list[dict[str, Any]]:
    if maximum <= 0:
        return []
    snapshot_at = _aware_datetime(as_of) or datetime.now(timezone.utc)
    cursor = database["newsaianalyses"].find(
        {
            "jsonValid": True,
            "newsId": {"$exists": True},
            "eventType": {"$type": "string"},
            "impactLevel": {"$in": ["low", "medium", "high"]},
            # LOCAL_LANGUAGE is the model's own output. It must never enter
            # continual training, consume retention capacity or influence the
            # dataset fingerprint.
            "modelProvider": {"$in": sorted(PROVIDER_WEIGHTS)},
            # A replay at time T can only use labels produced by T.
            "analyzedAt": {"$lte": snapshot_at},
        },
        {
            "newsId": 1,
            "modelProvider": 1,
            "modelName": 1,
            "modelVersion": 1,
            "promptVersion": 1,
            "eventType": 1,
            "impactLevel": 1,
            "currency": 1,
            "tone": 1,
            "affectedSymbols": 1,
            "titleFa": 1,
            "summaryFa": 1,
            "analyzedAt": 1,
        },
    ).sort([("analyzedAt", ASCENDING), ("_id", ASCENDING)])
    latest: dict[str, dict[str, Any]] = {}
    for analysis in cursor:
        provider = _clean_text(
            analysis.get("modelProvider") or "UNKNOWN",
            80,
        ).upper()
        analyzed_at = _aware_datetime(analysis.get("analyzedAt"))
        # Repeat the database predicate in-process so mocks, migrations and
        # mixed BSON types cannot weaken the point-in-time contract.
        if (
            provider not in PROVIDER_WEIGHTS
            or analyzed_at is None
            or analyzed_at > snapshot_at
        ):
            continue
        key = str(analysis.get("newsId"))
        # Prefer an independent teacher over a newer local self-label. Within
        # the same provider tier the chronological cursor still selects the
        # latest corrected analysis.
        if _prefer_news_analysis(latest.get(key), analysis):
            latest[key] = analysis
    values = list(latest.values())
    values.sort(
        key=lambda value: (
            _aware_datetime(value.get("analyzedAt"))
            or datetime.min.replace(tzinfo=timezone.utc),
            str(value.get("_id") or ""),
        )
    )
    # Keep at most N candidates per label stratum. The final global N cap is
    # intentionally delayed until after point-in-time raw resolution and
    # content de-duplication, otherwise newer weak labels can evict the older
    # independent teachers required by the chronological quality gate.
    trusted = [
        value
        for value in values
        if _clean_text(
            value.get("modelProvider") or "UNKNOWN",
            80,
        ).upper() in TRUSTED_TEACHERS
    ]
    untrusted = [
        value
        for value in values
        if _clean_text(
            value.get("modelProvider") or "UNKNOWN",
            80,
        ).upper() in PROVIDER_WEIGHTS
        and _clean_text(
            value.get("modelProvider") or "UNKNOWN",
            80,
        ).upper() not in TRUSTED_TEACHERS
    ]
    retained = [*trusted[-maximum:], *untrusted[-maximum:]]
    retained.sort(
        key=lambda value: (
            _aware_datetime(value.get("analyzedAt"))
            or datetime.min.replace(tzinfo=timezone.utc),
            str(value.get("_id") or ""),
        )
    )
    return retained


def _retain_bounded_rows(
    rows: Iterable[NewsLanguageRow],
    maximum: int,
) -> list[NewsLanguageRow]:
    """Return a causal N-row corpus while reserving teacher evidence."""
    if maximum <= 0:
        return []
    by_content: dict[str, NewsLanguageRow] = {}
    for row in rows:
        # This is deliberately stricter than _representations: self-labels
        # cannot affect counts, fingerprints, splits or retention at all.
        if row.provider not in PROVIDER_WEIGHTS:
            continue
        identity = row.content_hash or row.news_id
        previous = by_content.get(identity)
        if previous is None:
            by_content[identity] = row
            continue
        previous_rank = PROVIDER_SELECTION_PRIORITY.get(previous.provider, 0)
        candidate_rank = PROVIDER_SELECTION_PRIORITY.get(row.provider, 0)
        if (
            candidate_rank > previous_rank
            or (
                candidate_rank == previous_rank
                and (row.available_at, row.news_id)
                > (previous.available_at, previous.news_id)
            )
        ):
            by_content[identity] = row

    eligible = sorted(
        by_content.values(),
        key=lambda row: (row.available_at, row.news_id),
    )
    trusted = [row for row in eligible if row.provider in TRUSTED_TEACHERS]
    if len(trusted) >= maximum:
        return trusted[-maximum:]
    weak = [row for row in eligible if row.provider not in TRUSTED_TEACHERS]
    retained = [*trusted, *weak[-(maximum - len(trusted)):]]
    retained.sort(key=lambda row: (row.available_at, row.news_id))
    return retained


def load_news_language_rows(
    configuration: Settings,
    maximum: int,
) -> list[NewsLanguageRow]:
    client = MongoClient(
        configuration.mongo_uri,
        serverSelectionTimeoutMS=5_000,
    )
    try:
        database = client[configuration.mongo_db_name]
        snapshot_at = datetime.now(timezone.utc)
        analyses = _latest_analyses(
            database,
            maximum,
            as_of=snapshot_at,
        )
        object_ids = [
            analysis.get("newsId")
            for analysis in analyses
            if analysis.get("newsId") is not None
        ]
        raw_by_id = {
            str(document["_id"]): document
            for document in database["newsraws"].find(
                {
                    "_id": {"$in": object_ids},
                    "isDuplicate": {"$ne": True},
                },
                {
                    "title": 1,
                    "body": 1,
                    "source": 1,
                    "language": 1,
                    "contentHash": 1,
                    "publishedAt": 1,
                    "availableTime": 1,
                    "collectedAt": 1,
                },
            )
        }
        rows: list[NewsLanguageRow] = []
        for analysis in analyses:
            news_id = str(analysis.get("newsId"))
            raw = raw_by_id.get(news_id)
            if raw is None:
                continue
            title = _clean_text(raw.get("title"), 500)
            body = _clean_text(raw.get("body"), 6_000)
            if len(title) < 4:
                continue
            available_at = _aware_datetime(
                raw.get("availableTime")
                or raw.get("collectedAt")
                or raw.get("publishedAt")
            )
            label_available_at = _aware_datetime(analysis.get("analyzedAt"))
            if (
                available_at is None
                or label_available_at is None
                or available_at > snapshot_at
                or label_available_at > snapshot_at
            ):
                continue
            # Historical teacher backfills become learnable when their label
            # was generated, not at the old event timestamp. This prevents a
            # later label from leaking into an earlier chronological fold.
            point_in_time_available_at = max(
                available_at,
                label_available_at,
            )
            title_fa = _clean_text(analysis.get("titleFa"), 500)
            summary_fa = _clean_text(analysis.get("summaryFa"), 2_000)
            farsi_text = (
                f"{title_fa} [SEP] {summary_fa}"
                if title_fa and summary_fa
                else title_fa or summary_fa or None
            )
            provider = _clean_text(
                analysis.get("modelProvider") or "UNKNOWN",
                80,
            ).upper()
            symbols = tuple(
                symbol
                for symbol in TRACKED_SYMBOLS
                if symbol in set(analysis.get("affectedSymbols") or [])
            )
            labels = {
                "event_type": _canonical_event_type(
                    analysis.get("eventType")
                ),
                "impact_level": _canonical_impact(
                    analysis.get("impactLevel")
                ),
                "currency": _canonical_currency(
                    analysis.get("currency")
                ),
                "tone": _canonical_tone(analysis.get("tone")),
            }
            lineage = "|".join(
                [
                    news_id,
                    str(raw.get("contentHash") or ""),
                    provider,
                    str(analysis.get("modelVersion") or ""),
                    str(analysis.get("promptVersion") or ""),
                    available_at.isoformat(),
                    label_available_at.isoformat(),
                    *labels.values(),
                    *symbols,
                ]
            )
            rows.append(
                NewsLanguageRow(
                    news_id=news_id,
                    available_at=point_in_time_available_at,
                    # Publisher/source metadata is deliberately excluded from
                    # lexical features. Otherwise the classifier can memorize
                    # a provider instead of understanding the headline.
                    raw_text=f"{title} [SEP] {body}",
                    farsi_text=farsi_text,
                    labels=labels,
                    affected_symbols=symbols,
                    provider=provider,
                    lineage=lineage,
                    content_hash=_clean_text(raw.get("contentHash"), 200),
                    source_language=_clean_text(
                        raw.get("language") or "unknown",
                        30,
                    ).lower(),
                )
            )
        return _retain_bounded_rows(rows, maximum)
    finally:
        client.close()


def _dataset_fingerprint(rows: Iterable[NewsLanguageRow]) -> str:
    digest = sha256()
    digest.update(f"{ARTIFACT_SCHEMA_VERSION}\n".encode())
    for row in rows:
        digest.update(row.lineage.encode("utf-8", errors="replace"))
        digest.update(b"\n")
    return digest.hexdigest()


def _fit_task(
    matrix: Any,
    labels: list[str],
    weights: np.ndarray,
    seed: int,
    class_weight: str | dict[str, float] | None,
) -> dict[str, Any]:
    unique = sorted(set(labels))
    if len(unique) < 2:
        return {"kind": "constant", "label": unique[0]}
    classifier = LogisticRegression(
        max_iter=2_000,
        class_weight=class_weight,
        random_state=seed,
        solver="lbfgs",
    )
    classifier.fit(matrix, np.asarray(labels), sample_weight=weights)
    return {"kind": "classifier", "estimator": classifier}


def _tempered_class_weights(labels: list[str]) -> dict[str, float]:
    counts = {
        label: labels.count(label)
        for label in sorted(set(labels))
    }
    total = max(1, len(labels))
    classes = max(1, len(counts))
    return {
        label: min(5.0, math.sqrt(total / (classes * count)))
        for label, count in counts.items()
        if count > 0
    }


def _representations(
    rows: list[NewsLanguageRow],
) -> tuple[list[str], list[NewsLanguageRow], np.ndarray]:
    texts: list[str] = []
    owners: list[NewsLanguageRow] = []
    weights: list[float] = []
    for row in rows:
        provider_weight = PROVIDER_WEIGHTS.get(row.provider)
        if provider_weight is None:
            continue
        texts.append(row.raw_text)
        owners.append(row)
        weights.append(provider_weight)
        # Persian text emitted by the independent teacher is useful
        # cross-lingual augmentation, but is never treated as an independent
        # evaluation sample and receives a lower sample weight.
        if row.farsi_text and row.provider in TRUSTED_TEACHERS:
            texts.append(row.farsi_text)
            owners.append(row)
            weights.append(provider_weight * 0.70)
    return texts, owners, np.asarray(weights, dtype=float)


def _build_vectorizer(max_features: int) -> FeatureUnion:
    char_features = max(2_000, int(max_features * 0.68))
    word_features = max(1_000, max_features - char_features)
    return FeatureUnion(
        [
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.995,
                    max_features=char_features,
                    lowercase=True,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.995,
                    max_features=word_features,
                    lowercase=True,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[\w%.-]{2,}\b",
                    dtype=np.float32,
                ),
            ),
        ]
    )


def _load_multilingual_encoder(
    model_name: str,
) -> tuple[Any, Any, Any, str]:
    with _ENCODER_CACHE_LOCK:
        cached = _ENCODER_CACHE.get(model_name)
        if cached is not None:
            return cached
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
            from .resource_control import configure_torch_runtime
        except ImportError as error:
            raise RuntimeError(
                "NEWS_LANGUAGE_MULTILINGUAL_ENCODER_DEPENDENCY_MISSING"
            ) from error
        configure_torch_runtime(torch)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True,
            )
            model = AutoModel.from_pretrained(
                model_name,
                local_files_only=True,
            )
        except (OSError, ValueError) as error:
            raise RuntimeError(
                "NEWS_LANGUAGE_MULTILINGUAL_ENCODER_NOT_CACHED"
            ) from error
        model.eval()
        revision = str(
            getattr(model.config, "_commit_hash", None)
            or getattr(model.config, "_name_or_path", model_name)
        )
        cached = (tokenizer, model, torch, revision)
        _ENCODER_CACHE[model_name] = cached
        return cached


def _encode_uncached_texts(
    texts: list[str],
    *,
    model_name: str,
    batch_size: int,
    max_tokens: int,
) -> tuple[np.ndarray, str]:
    tokenizer, model, torch, revision = _load_multilingual_encoder(
        model_name
    )
    batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )
        with torch.inference_mode():
            output = model(**encoded)
            token_embeddings = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(
                token_embeddings.dtype
            )
            pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(
                dim=1
            ).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(
                pooled,
                p=2,
                dim=1,
            )
        batches.append(
            pooled.detach().cpu().numpy().astype(np.float32, copy=False)
        )
    return np.vstack(batches), revision


def _multilingual_embeddings(
    texts: list[str],
    *,
    model_name: str,
    batch_size: int,
    max_tokens: int,
) -> tuple[np.ndarray, str]:
    keys = [
        (model_name, sha256(text.encode("utf-8", errors="replace")).hexdigest())
        for text in texts
    ]
    missing_by_key: dict[tuple[str, str], str] = {}
    with _ENCODER_CACHE_LOCK:
        for key, text in zip(keys, texts):
            if key not in _TEXT_EMBEDDING_CACHE:
                missing_by_key.setdefault(key, text)
    revision = ""
    if missing_by_key:
        missing_keys = list(missing_by_key)
        encoded, revision = _encode_uncached_texts(
            [missing_by_key[key] for key in missing_keys],
            model_name=model_name,
            batch_size=batch_size,
            max_tokens=max_tokens,
        )
        with _ENCODER_CACHE_LOCK:
            if len(_TEXT_EMBEDDING_CACHE) > 50_000:
                _TEXT_EMBEDDING_CACHE.clear()
            for key, vector in zip(missing_keys, encoded):
                _TEXT_EMBEDDING_CACHE[key] = vector
    if not revision:
        _, _, _, revision = _load_multilingual_encoder(model_name)
    with _ENCODER_CACHE_LOCK:
        return (
            np.vstack([_TEXT_EMBEDDING_CACHE[key] for key in keys]),
            revision,
        )


def _augment_with_multilingual_embeddings(
    matrix: Any,
    texts: list[str],
    *,
    model_name: str | None,
    batch_size: int,
    max_tokens: int,
    weight: float,
) -> tuple[Any, str | None]:
    if not model_name:
        return matrix, None
    embeddings, revision = _multilingual_embeddings(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        max_tokens=max_tokens,
    )
    combined = hstack(
        [matrix, csr_matrix(embeddings * weight)],
        format="csr",
        dtype=np.float32,
    )
    return combined, revision


def _eligible_training_rows(
    rows: list[NewsLanguageRow],
    cutoff: datetime,
) -> list[NewsLanguageRow]:
    return [
        row
        for row in rows
        if row.available_at < cutoff and row.provider in PROVIDER_WEIGHTS
    ]


def _labels_for_task(
    rows: list[NewsLanguageRow],
    task: str,
) -> list[str]:
    if task in CORE_TASKS:
        return [row.labels[task] for row in rows]
    return [
        "yes" if task in row.affected_symbols else "no"
        for row in rows
    ]


def _weighting_candidates(
    labels: list[str],
) -> list[tuple[str, str | dict[str, float] | None]]:
    return [
        ("none", None),
        ("tempered_sqrt_inverse_frequency", _tempered_class_weights(labels)),
        ("balanced", "balanced"),
    ]


def _predict_task(model: Mapping[str, Any], matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    if model["kind"] == "constant":
        label = str(model["label"])
        return (
            np.full(matrix.shape[0], label, dtype=object),
            np.ones(matrix.shape[0], dtype=float),
        )
    estimator = model["estimator"]
    probabilities = estimator.predict_proba(matrix)
    indices = np.argmax(probabilities, axis=1)
    return estimator.classes_[indices], probabilities[np.arange(len(indices)), indices]


def _classification_metrics(
    truth: list[str],
    predicted: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    return {
        f"{prefix}_accuracy": float(accuracy_score(truth, predicted)),
        f"{prefix}_balanced_accuracy": float(
            balanced_accuracy_score(truth, predicted)
        ),
        f"{prefix}_macro_f1": float(
            f1_score(truth, predicted, average="macro", zero_division=0)
        ),
    }


def _confidence_metrics(
    truth: list[str],
    predicted: np.ndarray,
    confidences: np.ndarray,
    prefix: str,
) -> dict[str, float]:
    if not truth:
        return {}
    correct = np.asarray(
        [str(expected) == str(actual) for expected, actual in zip(truth, predicted)],
        dtype=float,
    )
    clipped = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        mask = (
            (clipped >= lower) & (clipped <= upper)
            if upper >= 1.0
            else (clipped >= lower) & (clipped < upper)
        )
        if not np.any(mask):
            continue
        ece += float(np.mean(mask)) * abs(
            float(np.mean(correct[mask])) - float(np.mean(clipped[mask]))
        )
    selected = clipped >= 0.60
    return {
        f"{prefix}_mean_confidence": float(np.mean(clipped)),
        f"{prefix}_expected_calibration_error": float(ece),
        f"{prefix}_coverage_at_0_60": float(np.mean(selected)),
        f"{prefix}_selective_accuracy_at_0_60": (
            float(np.mean(correct[selected])) if np.any(selected) else 0.0
        ),
    }


def _majority_macro_f1(labels: list[str]) -> float:
    if not labels:
        return 0.0
    counts = {
        label: labels.count(label)
        for label in set(labels)
    }
    majority = max(counts, key=counts.get)
    baseline = np.full(len(labels), majority, dtype=object)
    return float(
        f1_score(labels, baseline, average="macro", zero_division=0)
    )


def _select_confidence_threshold(
    truth: list[str],
    predicted: np.ndarray,
    confidences: np.ndarray,
) -> float:
    correct = np.asarray(
        [str(expected) == str(actual) for expected, actual in zip(truth, predicted)],
        dtype=float,
    )
    values = np.asarray(confidences, dtype=float)
    best = 0.60
    best_coverage = -1.0
    for threshold in np.linspace(0.45, 0.85, 17):
        mask = values >= threshold
        if not np.any(mask):
            continue
        coverage = float(np.mean(mask))
        accuracy = float(np.mean(correct[mask]))
        if accuracy >= 0.70 and coverage > best_coverage:
            best = float(threshold)
            best_coverage = coverage
    return best


def _artifact_directory(configuration: Settings) -> Path:
    directory = configuration.artifacts_path / "news-language"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _latest_pointer(configuration: Settings) -> Path:
    return _artifact_directory(configuration) / "latest.json"


def _candidate_pointer(configuration: Settings) -> Path:
    return _artifact_directory(configuration) / "latest-candidate.json"


def _save_registry(
    configuration: Settings,
    *,
    result: NewsLanguageTrainResult,
    started_at: datetime,
    finished_at: datetime,
    request: NewsLanguageTrainRequest,
) -> None:
    client = MongoClient(
        configuration.mongo_uri,
        serverSelectionTimeoutMS=5_000,
    )
    try:
        database = client[configuration.mongo_db_name]
        training_record = {
            "runId": result.run_id,
            "modelType": "multilingual_news_understanding",
            "startedAt": started_at,
            "finishedAt": finished_at,
            "status": result.status,
            "parameters": {
                "algorithm": ALGORITHM_NAME,
                "sampleCount": result.samples,
                "trainSamples": result.train_samples,
                "validationSamples": result.validation_samples,
                "testSamples": result.test_samples,
                "minimumTrustedSamples": request.minimum_trusted_samples,
                "maxFeatures": request.max_features,
                "validationFraction": request.validation_fraction,
                "testFraction": request.test_fraction,
                "seed": request.seed,
                "datasetFingerprint": result.dataset_fingerprint,
                "weakSupervision": True,
                "trustedEvaluationProviders": sorted(TRUSTED_TEACHERS),
                "selfTrainingProviderExcluded": "LOCAL_LANGUAGE",
                "sourceMetadataUsedAsFeature": False,
            },
            "metrics": result.metrics,
            "evaluation": {
                "split": "chronological_validation_and_locked_test",
                "labels": "independent_teacher_labels_not_market_truth",
                "persianRepresentationsKeptInsideSameTemporalPartition": True,
                "persianTeacherParaphrasesExcludedFromQualityGate": True,
                "sourceIndependent": True,
            },
            "researchOnly": True,
            "deploymentStage": "research_shadow",
            "finalTradeDecision": False,
            "logs": [result.detail],
            "artifactPath": result.artifact_path,
            "createdAt": started_at,
            "updatedAt": finished_at,
        }
        database["trainingruns"].create_index(
            [("runId", ASCENDING)],
            unique=True,
            name="runId_1",
        )
        database["trainingruns"].update_one(
            {"runId": result.run_id},
            {"$set": training_record},
            upsert=True,
        )
        if result.model_version and result.artifact_path:
            database["modelversions"].update_one(
                {"modelVersion": result.model_version},
                {
                    "$set": {
                        "modelVersion": result.model_version,
                        "modelType": "multilingual_news_understanding",
                        "algorithm": ALGORITHM_NAME,
                        "architecture": {
                            "id": ARTIFACT_SCHEMA_VERSION,
                            "inputKind": "raw_multilingual_text",
                            "tasks": [*CORE_TASKS, *TRACKED_SYMBOLS],
                            "structuredExtractor": OUTPUT_SCHEMA_VERSION,
                            "features": [
                                "frozen_multilingual_minilm_embeddings",
                                "character_ngrams",
                                "word_unigrams_bigrams",
                            ],
                        },
                        "artifactPath": result.artifact_path,
                        "datasetVersion": result.dataset_fingerprint,
                        "seed": request.seed,
                        "validationMetrics": result.metrics,
                        "status": (
                            "trained"
                            if result.status == "trained"
                            else "rejected"
                        ),
                        "researchOnly": True,
                        "deploymentStage": "research_shadow",
                        "finalTradeDecision": False,
                        "promotionGate": {
                            "executionAllowed": False,
                            "marketReactionModelRequired": True,
                            "humanLabelsRequiredForProduction": True,
                        },
                        "createdAt": finished_at,
                        "updatedAt": finished_at,
                    }
                },
                upsert=True,
            )
    finally:
        client.close()


def train_news_language_model(
    request: NewsLanguageTrainRequest,
    configuration: Settings,
) -> NewsLanguageTrainResult:
    global _MODEL_CACHE
    started_at = datetime.now(timezone.utc)
    rows = load_news_language_rows(configuration, request.max_samples)
    encoder_enabled = bool(
        getattr(
            configuration,
            "news_language_multilingual_encoder_enabled",
            False,
        )
    )
    encoder_name = (
        str(
            getattr(
                configuration,
                "news_language_embedding_model",
                DEFAULT_MULTILINGUAL_ENCODER,
            )
        )
        if encoder_enabled
        else None
    )
    encoder_batch_size = int(
        getattr(
            configuration,
            "news_language_encoder_batch_size",
            16,
        )
    )
    encoder_max_tokens = int(
        getattr(
            configuration,
            "news_language_encoder_max_tokens",
            192,
        )
    )
    embedding_weight = float(
        getattr(
            configuration,
            "news_language_embedding_weight",
            1.5,
        )
    )
    data_fingerprint = _dataset_fingerprint(rows)
    fingerprint = sha256(
        (
            f"{data_fingerprint}|encoder={encoder_name or 'disabled'}|"
            f"tokens={encoder_max_tokens}|weight={embedding_weight}|"
            f"features={request.max_features}"
        ).encode("utf-8")
    ).hexdigest()
    run_id = f"news_language_{fingerprint[:24]}"
    if len(rows) < request.minimum_samples:
        result = NewsLanguageTrainResult(
            run_id=run_id,
            status="skipped",
            detail="INSUFFICIENT_NEWS_LANGUAGE_SAMPLES",
            samples=len(rows),
            dataset_fingerprint=fingerprint,
        )
        _save_registry(
            configuration,
            result=result,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            request=request,
        )
        return result

    pointer = _latest_pointer(configuration)
    candidate_pointer = _candidate_pointer(configuration)
    unchanged_pointer = (
        candidate_pointer if candidate_pointer.exists() else pointer
    )
    if not request.force and unchanged_pointer.exists():
        try:
            previous = json.loads(
                unchanged_pointer.read_text(encoding="utf-8")
            )
            previous_path = Path(str(previous.get("artifactPath") or ""))
            if (
                previous.get("datasetFingerprint") == fingerprint
                and previous_path.is_file()
            ):
                previous_artifact = joblib.load(previous_path)
                previous_metrics = (
                    previous_artifact.get("metrics", {})
                    if isinstance(previous_artifact, dict)
                    and isinstance(previous_artifact.get("metrics"), dict)
                    else {}
                )
                return NewsLanguageTrainResult(
                    run_id=run_id,
                    model_version=str(previous["modelVersion"]),
                    status="skipped",
                    detail="NEWS_LANGUAGE_DATASET_UNCHANGED",
                    samples=len(rows),
                    train_samples=int(
                        previous_metrics.get(
                            "selection_train_documents",
                            0,
                        )
                    ),
                    validation_samples=int(
                        previous_metrics.get("validation_documents", 0)
                    ),
                    test_samples=int(
                        previous_metrics.get(
                            "locked_test_documents",
                            0,
                        )
                    ),
                    metrics={
                        str(key): float(value)
                        for key, value in previous_metrics.items()
                        if isinstance(value, (int, float))
                        and math.isfinite(float(value))
                    },
                    artifact_path=str(previous_path),
                    dataset_fingerprint=fingerprint,
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    if request.validation_fraction + request.test_fraction >= 0.5:
        raise ValueError("NEWS_LANGUAGE_EVALUATION_FRACTIONS_INVALID")
    trusted_rows = [
        row
        for row in rows
        if row.provider in TRUSTED_TEACHERS
    ]
    if len(trusted_rows) < request.minimum_trusted_samples:
        result = NewsLanguageTrainResult(
            run_id=run_id,
            status="skipped",
            detail="INSUFFICIENT_TRUSTED_NEWS_LANGUAGE_LABELS",
            samples=len(rows),
            dataset_fingerprint=fingerprint,
            metrics={
                "dataset_samples": float(len(rows)),
                "trusted_teacher_documents": float(len(trusted_rows)),
                "minimum_trusted_teacher_documents": float(
                    request.minimum_trusted_samples
                ),
                "local_language_self_labels_excluded": float(
                    sum(row.provider == "LOCAL_LANGUAGE" for row in rows)
                ),
            },
        )
        _save_registry(
            configuration,
            result=result,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            request=request,
        )
        return result
    validation_start = max(
        1,
        math.floor(
            len(trusted_rows)
            * (1 - request.validation_fraction - request.test_fraction)
        ),
    )
    test_start = max(
        validation_start + 1,
        math.floor(
            len(trusted_rows) * (1 - request.test_fraction)
        ),
    )
    test_start = min(len(trusted_rows) - 1, test_start)
    selection_teacher_rows = trusted_rows[:validation_start]
    validation_rows = trusted_rows[validation_start:test_start]
    final_teacher_rows = trusted_rows[:test_start]
    test_rows = trusted_rows[test_start:]
    selection_train_rows = _eligible_training_rows(
        rows,
        validation_rows[0].available_at,
    )
    final_train_rows = _eligible_training_rows(
        rows,
        test_rows[0].available_at,
    )
    if not selection_train_rows or not final_train_rows:
        raise ValueError("NEWS_LANGUAGE_TEMPORAL_TRAINING_SLICE_EMPTY")
    all_tasks = (*CORE_TASKS, *TRACKED_SYMBOLS)

    # Select imbalance treatment only on the chronological validation slice.
    selection_texts, selection_owners, selection_weights = _representations(
        selection_train_rows
    )
    selection_vectorizer = _build_vectorizer(request.max_features)
    selection_sparse = selection_vectorizer.fit_transform(selection_texts)
    selection_matrix, encoder_revision = _augment_with_multilingual_embeddings(
        selection_sparse,
        selection_texts,
        model_name=encoder_name,
        batch_size=encoder_batch_size,
        max_tokens=encoder_max_tokens,
        weight=embedding_weight,
    )
    validation_texts = [row.raw_text for row in validation_rows]
    validation_sparse = selection_vectorizer.transform(validation_texts)
    validation_matrix, _ = _augment_with_multilingual_embeddings(
        validation_sparse,
        validation_texts,
        model_name=encoder_name,
        batch_size=encoder_batch_size,
        max_tokens=encoder_max_tokens,
        weight=embedding_weight,
    )
    metrics: dict[str, float] = {}
    selected_weighting: dict[str, str] = {}
    selected_thresholds: dict[str, float] = {}
    for task in all_tasks:
        labels = _labels_for_task(selection_owners, task)
        validation_truth = _labels_for_task(validation_rows, task)
        best_name = "none"
        best_score = (-1.0, -1.0, -1.0)
        best_prediction: np.ndarray | None = None
        best_confidences: np.ndarray | None = None
        for name, class_weight in _weighting_candidates(labels):
            model = _fit_task(
                selection_matrix,
                labels,
                selection_weights,
                request.seed,
                class_weight,
            )
            predicted, confidences = _predict_task(
                model,
                validation_matrix,
            )
            score = (
                float(
                    f1_score(
                        validation_truth,
                        predicted,
                        average="macro",
                        zero_division=0,
                    )
                ),
                float(
                    balanced_accuracy_score(
                        validation_truth,
                        predicted,
                    )
                ),
                float(accuracy_score(validation_truth, predicted)),
            )
            if score > best_score:
                best_name = name
                best_score = score
                best_prediction = predicted
                best_confidences = confidences
        assert best_prediction is not None
        assert best_confidences is not None
        selected_weighting[task] = best_name
        selected_thresholds[task] = _select_confidence_threshold(
            validation_truth,
            best_prediction,
            best_confidences,
        )
        metric_task = (
            task if task in CORE_TASKS else f"symbol_{task.lower()}"
        )
        trusted_prefix = (
            f"validation_trusted_teacher_raw_{metric_task}"
        )
        metrics.update(
            _classification_metrics(
                validation_truth,
                best_prediction,
                trusted_prefix,
            )
        )
        metrics.update(
            _confidence_metrics(
                validation_truth,
                best_prediction,
                best_confidences,
                trusted_prefix,
            )
        )
        # Compatibility aliases remain available to older dashboards and
        # Telegram formatter versions, but now point to independent-teacher
        # evaluation rather than self-generated local labels.
        for suffix in ("accuracy", "balanced_accuracy", "macro_f1"):
            metrics[
                f"validation_weak_label_raw_{metric_task}_{suffix}"
            ] = metrics[f"{trusted_prefix}_{suffix}"]

    # Refit the selected specifications on train+validation. The locked tail
    # remains untouched until this final evaluation.
    train_texts, train_owners, final_weights = _representations(
        final_train_rows
    )
    vectorizer = _build_vectorizer(request.max_features)
    train_sparse = vectorizer.fit_transform(train_texts)
    train_matrix, final_encoder_revision = (
        _augment_with_multilingual_embeddings(
            train_sparse,
            train_texts,
            model_name=encoder_name,
            batch_size=encoder_batch_size,
            max_tokens=encoder_max_tokens,
            weight=embedding_weight,
        )
    )
    encoder_revision = final_encoder_revision or encoder_revision
    task_models: dict[str, dict[str, Any]] = {}
    for task in all_tasks:
        labels = _labels_for_task(train_owners, task)
        selected = selected_weighting[task]
        class_weight: str | dict[str, float] | None = (
            None
            if selected == "none"
            else _tempered_class_weights(labels)
            if selected == "tempered_sqrt_inverse_frequency"
            else "balanced"
        )
        task_models[task] = _fit_task(
            train_matrix,
            labels,
            final_weights,
            request.seed,
            class_weight,
        )

    raw_test_texts = [row.raw_text for row in test_rows]
    raw_test_sparse = vectorizer.transform(raw_test_texts)
    raw_test_matrix, _ = _augment_with_multilingual_embeddings(
        raw_test_sparse,
        raw_test_texts,
        model_name=encoder_name,
        batch_size=encoder_batch_size,
        max_tokens=encoder_max_tokens,
        weight=embedding_weight,
    )
    for task in all_tasks:
        predicted, confidences = _predict_task(
            task_models[task],
            raw_test_matrix,
        )
        metric_task = (
            task if task in CORE_TASKS else f"symbol_{task.lower()}"
        )
        trusted_prefix = (
            f"locked_test_trusted_teacher_raw_{metric_task}"
        )
        metrics.update(
            _classification_metrics(
                _labels_for_task(test_rows, task),
                predicted,
                trusted_prefix,
            )
        )
        metrics.update(
            _confidence_metrics(
                _labels_for_task(test_rows, task),
                predicted,
                confidences,
                trusted_prefix,
            )
        )
        for suffix in ("accuracy", "balanced_accuracy", "macro_f1"):
            metrics[
                f"locked_test_weak_label_raw_{metric_task}_{suffix}"
            ] = metrics[f"{trusted_prefix}_{suffix}"]

    farsi_test_rows = [row for row in test_rows if row.farsi_text]
    if farsi_test_rows:
        farsi_texts = [
            str(row.farsi_text)
            for row in farsi_test_rows
        ]
        farsi_sparse = vectorizer.transform(farsi_texts)
        farsi_matrix, _ = _augment_with_multilingual_embeddings(
            farsi_sparse,
            farsi_texts,
            model_name=encoder_name,
            batch_size=encoder_batch_size,
            max_tokens=encoder_max_tokens,
            weight=embedding_weight,
        )
        for task in ("event_type", "impact_level", "currency"):
            predicted, _ = _predict_task(task_models[task], farsi_matrix)
            metrics.update(
                _classification_metrics(
                    _labels_for_task(farsi_test_rows, task),
                    predicted,
                    f"locked_test_teacher_translation_fa_{task}",
                )
            )
    metrics.update(
        {
            "dataset_samples": float(len(rows)),
            "selection_train_documents": float(len(selection_train_rows)),
            "selection_trusted_teacher_documents": float(
                len(selection_teacher_rows)
            ),
            "validation_documents": float(len(validation_rows)),
            "train_documents": float(len(final_train_rows)),
            "train_trusted_teacher_documents": float(
                len(final_teacher_rows)
            ),
            "train_representations": float(len(train_texts)),
            "locked_test_documents": float(len(test_rows)),
            "locked_test_farsi_documents": float(len(farsi_test_rows)),
            "trusted_teacher_documents": float(len(trusted_rows)),
            "local_rule_training_documents": float(
                sum(
                    row.provider == "LOCAL_RULES"
                    for row in final_train_rows
                )
            ),
            "local_language_self_labels_excluded": float(
                sum(row.provider == "LOCAL_LANGUAGE" for row in rows)
            ),
            "source_metadata_used_as_feature": 0.0,
            "multilingual_encoder_enabled": float(bool(encoder_name)),
            "multilingual_embedding_dimensions": float(
                train_matrix.shape[1] - train_sparse.shape[1]
            ),
            "arvan_teacher_fraction": float(
                sum(row.provider == "ARVAN" for row in rows) / len(rows)
            ),
        }
    )
    validation_event_f1 = metrics.get(
        "validation_weak_label_raw_event_type_macro_f1",
        0.0,
    )
    test_event_f1 = metrics.get(
        "locked_test_weak_label_raw_event_type_macro_f1",
        0.0,
    )
    validation_impact_f1 = metrics.get(
        "validation_weak_label_raw_impact_level_macro_f1",
        0.0,
    )
    test_impact_f1 = metrics.get(
        "locked_test_weak_label_raw_impact_level_macro_f1",
        0.0,
    )
    validation_currency_f1 = metrics.get(
        "validation_weak_label_raw_currency_macro_f1",
        0.0,
    )
    test_currency_f1 = metrics.get(
        "locked_test_weak_label_raw_currency_macro_f1",
        0.0,
    )
    baselines = {
        "validation_event": _majority_macro_f1(
            _labels_for_task(validation_rows, "event_type")
        ),
        "test_event": _majority_macro_f1(
            _labels_for_task(test_rows, "event_type")
        ),
        "validation_impact": _majority_macro_f1(
            _labels_for_task(validation_rows, "impact_level")
        ),
        "test_impact": _majority_macro_f1(
            _labels_for_task(test_rows, "impact_level")
        ),
        "validation_currency": _majority_macro_f1(
            _labels_for_task(validation_rows, "currency")
        ),
        "test_currency": _majority_macro_f1(
            _labels_for_task(test_rows, "currency")
        ),
    }
    metrics.update(
        {
            f"{name}_majority_macro_f1": value
            for name, value in baselines.items()
        }
    )
    quality_passed = (
        len(validation_rows) >= 40
        and len(test_rows) >= 40
        and validation_event_f1 >= 0.25
        and test_event_f1 >= 0.25
        and validation_event_f1
        >= baselines["validation_event"] + 0.01
        and test_event_f1 >= baselines["test_event"] + 0.01
        and validation_impact_f1 >= 0.35
        and test_impact_f1 >= 0.35
        and validation_impact_f1 >= baselines["validation_impact"]
        and test_impact_f1 >= baselines["test_impact"]
        and validation_currency_f1 >= 0.20
        and test_currency_f1 >= 0.20
        and validation_currency_f1
        >= baselines["validation_currency"]
        and test_currency_f1 >= baselines["test_currency"]
    )
    metrics["quality_gate_passed"] = float(quality_passed)
    trained_at = datetime.now(timezone.utc)
    model_version = (
        f"multilingual_news_understanding-"
        f"{trained_at.strftime('%Y%m%dT%H%M%S%fZ')}-"
        f"{fingerprint[:8]}"
    )
    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": model_version,
        "dataset_fingerprint": fingerprint,
        "data_fingerprint": data_fingerprint,
        "trained_at": trained_at.isoformat(),
        "algorithm": ALGORITHM_NAME,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
        "selection_training_cutoff": selection_teacher_rows[
            -1
        ].available_at.isoformat(),
        "validation_start": validation_rows[0].available_at.isoformat(),
        "training_cutoff": final_teacher_rows[-1].available_at.isoformat(),
        "test_start": test_rows[0].available_at.isoformat(),
        "weak_supervision": True,
        "trusted_evaluation_providers": sorted(TRUSTED_TEACHERS),
        "self_training_provider_excluded": "LOCAL_LANGUAGE",
        "source_metadata_used_as_feature": False,
        "persian_teacher_paraphrases_in_quality_gate": False,
        "multilingual_encoder": {
            "enabled": bool(encoder_name),
            "model_name": encoder_name,
            "revision": encoder_revision,
            "max_tokens": encoder_max_tokens,
            "embedding_weight": embedding_weight,
            "frozen": True,
        },
        "research_only": True,
        "execution_allowed": False,
        "vectorizer": vectorizer,
        "tasks": task_models,
        "selected_class_weighting": selected_weighting,
        "task_confidence_thresholds": selected_thresholds,
        "tracked_symbols": TRACKED_SYMBOLS,
        "metrics": metrics,
    }
    artifact_path = (
        _artifact_directory(configuration)
        / f"{model_version}.joblib"
    )
    temporary_artifact = artifact_path.with_suffix(".joblib.tmp")
    joblib.dump(artifact, temporary_artifact, compress=3)
    temporary_artifact.replace(artifact_path)
    artifact_hash = sha256(artifact_path.read_bytes()).hexdigest()
    pointer_payload = {
        "modelVersion": model_version,
        "artifactPath": str(artifact_path.resolve()),
        "artifactHash": artifact_hash,
        "datasetFingerprint": fingerprint,
        "status": "trained" if quality_passed else "rejected",
        "updatedAt": trained_at.isoformat(),
        "researchOnly": True,
        "executionAllowed": False,
    }
    temporary_candidate = candidate_pointer.with_suffix(".json.tmp")
    temporary_candidate.write_text(
        json.dumps(pointer_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_candidate.replace(candidate_pointer)
    # A rejected challenger must never take a previously accepted local
    # language model offline. Only a passing artifact becomes the serving
    # pointer; the rejected candidate remains auditable separately.
    if quality_passed or not pointer.exists():
        temporary_pointer = pointer.with_suffix(".json.tmp")
        temporary_pointer.write_text(
            json.dumps(pointer_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_pointer.replace(pointer)
    result = NewsLanguageTrainResult(
        run_id=run_id,
        model_version=model_version,
        status="trained" if quality_passed else "rejected",
        detail=(
            "NEWS_LANGUAGE_TEMPORAL_QUALITY_GATE_PASSED"
            if quality_passed
            else "NEWS_LANGUAGE_TEMPORAL_QUALITY_GATE_REJECTED"
        ),
        samples=len(rows),
        train_samples=len(selection_train_rows),
        validation_samples=len(validation_rows),
        test_samples=len(test_rows),
        metrics=metrics,
        artifact_path=str(artifact_path.resolve()),
        dataset_fingerprint=fingerprint,
    )
    _save_registry(
        configuration,
        result=result,
        started_at=started_at,
        finished_at=trained_at,
        request=request,
    )
    if quality_passed:
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE = (str(artifact_path.resolve()), artifact)
    return result


def news_language_status(configuration: Settings) -> dict[str, Any]:
    pointer = _latest_pointer(configuration)
    if not pointer.exists():
        return {
            "available": False,
            "detail": "NEWS_LANGUAGE_MODEL_NOT_TRAINED",
            "researchOnly": True,
            "executionAllowed": False,
        }
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        artifact_path = Path(str(payload.get("artifactPath") or ""))
        return {
            "available": artifact_path.is_file(),
            "detail": (
                "NEWS_LANGUAGE_MODEL_AVAILABLE"
                if artifact_path.is_file()
                else "NEWS_LANGUAGE_ARTIFACT_MISSING"
            ),
            **payload,
        }
    except (OSError, ValueError, TypeError):
        return {
            "available": False,
            "detail": "NEWS_LANGUAGE_STATUS_INVALID",
            "researchOnly": True,
            "executionAllowed": False,
        }


def _load_latest_artifact(configuration: Settings) -> dict[str, Any]:
    global _MODEL_CACHE
    status = news_language_status(configuration)
    if not status.get("available"):
        raise ValueError("NEWS_LANGUAGE_MODEL_NOT_AVAILABLE")
    if status.get("status") != "trained":
        raise ValueError("NEWS_LANGUAGE_MODEL_QUALITY_REJECTED")
    path = str(status["artifactPath"])
    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE is not None and _MODEL_CACHE[0] == path:
            return _MODEL_CACHE[1]
        artifact = joblib.load(path)
        if (
            not isinstance(artifact, dict)
            or artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION
            or artifact.get("execution_allowed") is not False
        ):
            raise ValueError("NEWS_LANGUAGE_ARTIFACT_CONTRACT_INVALID")
        _MODEL_CACHE = (path, artifact)
        return artifact


def predict_news_language(
    request: NewsLanguagePredictRequest,
    configuration: Settings,
) -> NewsLanguagePrediction:
    artifact = _load_latest_artifact(configuration)
    title = _clean_text(request.title, 500)
    body = _clean_text(request.body, 6_000)
    source = _clean_text(request.source, 200)
    # Source is retained for provenance/quality flags, but intentionally not
    # supplied to the classifier to prevent publisher memorization.
    text = f"{title} [SEP] {body}"
    structured = _structured_understanding(
        title,
        body,
        source,
    )
    sparse_matrix = artifact["vectorizer"].transform([text])
    encoder_contract = artifact.get("multilingual_encoder", {})
    encoder_model_name = (
        str(encoder_contract.get("model_name"))
        if encoder_contract.get("enabled")
        and encoder_contract.get("model_name")
        else None
    )
    matrix, encoder_revision = _augment_with_multilingual_embeddings(
        sparse_matrix,
        [text],
        model_name=encoder_model_name,
        batch_size=1,
        max_tokens=int(encoder_contract.get("max_tokens", 192)),
        weight=float(encoder_contract.get("embedding_weight", 1.5)),
    )
    expected_revision = encoder_contract.get("revision")
    if (
        expected_revision
        and encoder_revision
        and str(expected_revision) != str(encoder_revision)
    ):
        raise ValueError("NEWS_LANGUAGE_ENCODER_REVISION_MISMATCH")
    predictions: dict[str, str] = {}
    confidences: dict[str, float] = {}
    for task, model in artifact["tasks"].items():
        labels, probabilities = _predict_task(model, matrix)
        predictions[str(task)] = str(labels[0])
        confidences[str(task)] = float(probabilities[0])
    thresholds = artifact.get("task_confidence_thresholds", {})
    learned_affected = [
        symbol
        for symbol in TRACKED_SYMBOLS
        if predictions.get(symbol) == "yes"
        and confidences.get(symbol, 0.0)
        >= float(thresholds.get(symbol, 0.55))
    ]
    affected = list(structured["affected_symbols"])
    for symbol in learned_affected:
        if symbol not in affected:
            affected.append(symbol)

    learned_event = predictions["event_type"]
    raw_event_family = str(structured["event_family"])
    extracted_event = _broad_event_type(
        raw_event_family
    )
    event_type = learned_event
    if (
        extracted_event != "other"
        and float(structured["event_confidence"]) >= 0.70
    ):
        event_type = extracted_event
    effective_event_family = raw_event_family
    quality_flags = list(structured["quality_flags"])
    if raw_event_family == "other" and learned_event != "other":
        effective_event_family = {
            "economic_activity": "activity",
        }.get(learned_event, learned_event)
        quality_flags = [
            flag
            for flag in quality_flags
            if flag != "NO_RECOGNIZED_EVENT"
        ]
        quality_flags.append(
            "EVENT_FAMILY_FROM_MULTILINGUAL_ENCODER"
        )
    if (
        learned_event not in {"other", "market_news"}
        and extracted_event not in {"other", "market_news"}
        and learned_event != extracted_event
    ):
        quality_flags.append("LEARNED_AND_LEXICAL_EVENT_CONFLICT")

    impact_level = predictions["impact_level"]
    learned_currency = predictions["currency"]
    tracked_currencies = [
        currency
        for currency in structured["currencies"]
        if currency in {"USD", "EUR", "GBP", "JPY", "XAU"}
    ]
    currency = (
        tracked_currencies[0]
        if tracked_currencies
        else learned_currency
    )
    currencies = list(structured["currencies"])
    if learned_currency != "NONE" and learned_currency not in currencies:
        currencies.append(learned_currency)
        quality_flags = [
            flag
            for flag in quality_flags
            if flag != "NO_RECOGNIZED_MARKET_ENTITY"
        ]
        quality_flags.append("CURRENCY_FROM_MULTILINGUAL_ENCODER")
    countries = list(structured["countries"])
    learned_country = {
        "USD": "US",
        "EUR": "EU",
        "GBP": "GB",
        "JPY": "JP",
        "XAU": "GLOBAL",
    }.get(learned_currency)
    if learned_country and learned_country not in countries:
        countries.append(learned_country)
    if (
        tracked_currencies
        and learned_currency != "NONE"
        and learned_currency != tracked_currencies[0]
    ):
        quality_flags.append("LEARNED_AND_ENTITY_CURRENCY_CONFLICT")

    stance = str(structured["stance"])
    tone = (
        stance
        if stance in {"hawkish", "dovish", "mixed", "neutral"}
        else predictions["tone"]
    )
    event_confidence = (
        max(
            confidences.get("event_type", 0.0),
            float(structured["event_confidence"]),
        )
        if event_type == extracted_event
        else confidences.get("event_type", 0.0)
    )
    currency_confidence = (
        max(confidences.get("currency", 0.0), 0.80)
        if tracked_currencies
        else confidences.get("currency", 0.0)
    )
    structured_confidence = float(structured["structured_confidence"])
    if raw_event_family == "other" and learned_event != "other":
        structured_confidence = max(
            structured_confidence,
            0.60 * confidences.get("event_type", 0.0),
        )
    if learned_currency != "NONE":
        structured_confidence = max(
            structured_confidence,
            0.50 * currency_confidence,
        )
    confidence = float(
        0.35 * event_confidence
        + 0.30 * confidences.get("impact_level", 0.0)
        + 0.15 * currency_confidence
        + 0.20 * structured_confidence
    )
    model_core_below_threshold = any(
        confidences.get(task, 0.0)
        < float(thresholds.get(task, 0.60))
        for task in ("event_type", "impact_level")
    )
    abstained = (
        confidence < 0.58
        or event_type == "other"
        or not affected
        or (
            model_core_below_threshold
            and structured_confidence < 0.65
        )
        or "RUMOR_OR_UNCONFIRMED"
        in structured["uncertainty_flags"]
    )
    if model_core_below_threshold:
        quality_flags.append("LOW_CORE_TASK_CONFIDENCE")
    if not affected:
        quality_flags.append("NO_TRACKED_SYMBOL_IDENTIFIED")
    if abstained:
        quality_flags.append("ABSTAINED_FROM_ACTIONABLE_CLASSIFICATION")
    quality_flags.append("SOURCE_METADATA_EXCLUDED_FROM_MODEL_FEATURES")
    quality_flags = list(dict.fromkeys(quality_flags))

    event_fa = {
        "central_bank": "سیاست بانک مرکزی",
        "inflation": "تورم",
        "labor_market": "بازار کار",
        "growth": "رشد اقتصادی",
        "activity": "شاخص‌های فعالیت اقتصادی",
        "consumption": "مصرف و خرده‌فروشی",
        "trade": "تجارت خارجی",
        "housing": "بازار مسکن",
        "fiscal": "سیاست مالی و بودجه",
        "geopolitical": "ریسک ژئوپلیتیک",
        "commodity": "کالا و طلا",
        "corporate_market": "بازار سهام و شرکت‌ها",
        "market_news": "تحولات بازار",
        "other": "رویداد نامشخص",
    }.get(effective_event_family, "رویداد اقتصادی")
    impact_fa = {"low": "کم", "medium": "متوسط", "high": "زیاد"}[
        impact_level
    ]
    currency_fa = {
        "USD": "دلار آمریکا",
        "EUR": "یورو",
        "GBP": "پوند بریتانیا",
        "JPY": "ین ژاپن",
        "XAU": "طلا",
        "NONE": "بازار جهانی",
    }.get(currency, currency)
    symbol_text = "، ".join(affected) if affected else "نامشخص"
    phase_fa = {
        "scheduled": "زمان‌بندی‌شده",
        "pre_release": "پیش از انتشار",
        "released": "منتشرشده",
        "revised": "بازبینی‌شده",
        "commentary": "اظهارنظر/سخنرانی",
        "unknown": "نامشخص",
    }[str(structured["event_phase"])]
    horizon_fa = {
        "immediate": "فوری",
        "intraday": "درون‌روز",
        "multiday": "چندروزه",
        "structural": "ساختاری/بلندمدت",
        "unknown": "نامشخص",
    }[str(structured["time_horizon"])]
    stance_fa = {
        "hawkish": "انقباضی",
        "dovish": "انبساطی",
        "mixed": "ترکیبی",
        "neutral": "خنثی",
        "unknown": "نامشخص",
    }[stance]
    risk_fa = {
        "risk_on": "ریسک‌پذیر",
        "risk_off": "ریسک‌گریز",
        "neutral": "خنثی",
        "unknown": "نامشخص",
    }[str(structured["risk_sentiment"])]
    role_fa = {
        "actual": "واقعی",
        "forecast": "پیش‌بینی",
        "previous": "قبلی",
        "revised": "بازبینی",
        "change": "تغییر",
        "target": "هدف",
        "other": "عدد",
    }
    numeric_text = "؛ ".join(
        f"{role_fa.get(str(claim['role']), 'عدد')} "
        f"{claim['raw_value']}"
        for claim in structured["numeric_claims"][:6]
    )
    comparison = next(
        (
            str(claim["comparison"])
            for claim in structured["numeric_claims"]
            if claim["role"] == "actual"
            and claim["comparison"] != "unknown"
        ),
        "unknown",
    )
    comparison_fa = {
        "above_forecast": "رقم واقعی از پیش‌بینی بیشتر است",
        "below_forecast": "رقم واقعی از پیش‌بینی کمتر است",
        "in_line": "رقم واقعی مطابق پیش‌بینی است",
        "not_applicable": "",
        "unknown": "",
    }[comparison]
    qualifier = (
        "مدل به‌علت اطمینان ناکافی از نتیجه صرف‌نظر کرده است."
        if abstained
        else "درک ساختاری خبر با اطمینان قابل‌قبول انجام شد."
    )
    return NewsLanguagePrediction(
        schema_version=OUTPUT_SCHEMA_VERSION,
        model_version=str(artifact["model_version"]),
        event_type=event_type,
        event_family=effective_event_family,
        impact_level=impact_level,
        currency=None if currency == "NONE" else currency,
        currencies=currencies,
        countries=countries,
        central_banks=list(structured["central_banks"]),
        tone=tone,
        stance=stance,
        risk_sentiment=str(structured["risk_sentiment"]),
        event_phase=str(structured["event_phase"]),
        time_horizon=str(structured["time_horizon"]),
        numeric_claims=list(structured["numeric_claims"]),
        uncertainty_flags=list(structured["uncertainty_flags"]),
        quality_flags=quality_flags,
        affected_symbols=affected,
        task_confidences={
            **{
                key: value
                for key, value in confidences.items()
                if key in {*CORE_TASKS, *TRACKED_SYMBOLS}
            },
            "structured_event": event_confidence,
            "structured_overall": structured_confidence,
        },
        structured_confidence=structured_confidence,
        confidence=max(0.0, min(1.0, confidence)),
        abstained=abstained,
        title_fa=f"درک خبر {event_fa} مرتبط با {currency_fa}",
        summary_fa=(
            f"نوع خبر: «{event_fa}»؛ مرحله: {phase_fa}؛ "
            f"سطح اثر زبانی: {impact_fa}؛ افق متن: {horizon_fa}. "
            f"لحن سیاستی: {stance_fa}؛ فضای ریسک: {risk_fa}. "
            f"نمادهای مرتبط: {symbol_text}."
            f"{f' اعداد استخراج‌شده: {numeric_text}.' if numeric_text else ''} "
            f"{qualifier}"
        ),
        market_impact_fa=(
            f"{comparison_fa + '. ' if comparison_fa else ''}"
            "این مقایسه فقط معنای عددی خبر را نشان می‌دهد؛ اثر جهت‌دار آن "
            "به نوع شاخص، وضعیت بازار، واکنش واقعی قیمت، اسپرد، تقویم و "
            "تأیید مدل چندافقی وابسته است و به‌تنهایی مجوز معامله نیست."
        ),
        research_only=True,
        execution_allowed=False,
    )
