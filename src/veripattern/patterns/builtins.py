"""Built-in semantic patterns. Every pattern validates *format only* and documents what it cannot establish."""

from __future__ import annotations

import datetime as _dt
import ipaddress
import re
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from veripattern.patterns.registry import PatternRegistry

ISO_3166_ALPHA2 = frozenset(
    ["AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX", "AZ", "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS", "BT", "BV", "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN", "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM", "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF", "GG", "GH", "GI", "GL", "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM", "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ", "IR", "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC", "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK", "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW", "MX", "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG", "PH", "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW", "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR", "SS", "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO", "TR", "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI", "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW"]
)
ISO_4217_CODES = frozenset(
    ["AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN", "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BRL", "BSD", "BTN", "BWP", "BYN", "BZD", "CAD", "CDF", "CHF", "CLP", "CNY", "COP", "CRC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP", "DZD", "EGP", "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS", "GIP", "GMD", "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF", "IDR", "ILS", "INR", "IQD", "IRR", "ISK", "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF", "KPW", "KRW", "KWD", "KYD", "KZT", "LAK", "LBP", "LKR", "LRD", "LSL", "LYD", "MAD", "MDL", "MGA", "MKD", "MMK", "MNT", "MOP", "MRU", "MUR", "MVR", "MWK", "MXN", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR", "NZD", "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR", "RON", "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK", "SGD", "SHP", "SLE", "SOS", "SRD", "SSP", "STN", "SVC", "SYP", "SZL", "THB", "TJS", "TMT", "TND", "TOP", "TRY", "TTD", "TWD", "TZS", "UAH", "UGX", "USD", "UYU", "UZS", "VES", "VND", "VUV", "WST", "XAF", "XCD", "XOF", "XPF", "YER", "ZAR", "ZMW", "ZWG"]
)
ISO_639_1_CODES = frozenset(
    ["aa", "ab", "ae", "af", "ak", "am", "an", "ar", "as", "av", "ay", "az", "ba", "be", "bg", "bh", "bi", "bm", "bn", "bo", "br", "bs", "ca", "ce", "ch", "co", "cr", "cs", "cu", "cv", "cy", "da", "de", "dv", "dz", "ee", "el", "en", "eo", "es", "et", "eu", "fa", "ff", "fi", "fj", "fo", "fr", "fy", "ga", "gd", "gl", "gn", "gu", "gv", "ha", "he", "hi", "ho", "hr", "ht", "hu", "hy", "hz", "ia", "id", "ie", "ig", "ii", "ik", "io", "is", "it", "iu", "ja", "jv", "ka", "kg", "ki", "kj", "kk", "kl", "km", "kn", "ko", "kr", "ks", "ku", "kv", "kw", "ky", "la", "lb", "lg", "li", "ln", "lo", "lt", "lu", "lv", "mg", "mh", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "na", "nb", "nd", "ne", "ng", "nl", "nn", "no", "nr", "nv", "ny", "oc", "oj", "om", "or", "os", "pa", "pi", "pl", "ps", "pt", "qu", "rm", "rn", "ro", "ru", "rw", "sa", "sc", "sd", "se", "sg", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sv", "sw", "ta", "te", "tg", "th", "ti", "tk", "tl", "tn", "to", "tr", "ts", "tt", "tw", "ty", "ug", "uk", "ur", "uz", "ve", "vi", "vo", "wa", "wo", "xh", "yi", "yo", "za", "zh", "zu"]
)

_EMAIL = re.compile(
    r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}"
)
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ISO_ZONE = r"(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])?"
_ISO_CLOCK = r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:[.,][0-9]{1,6})?)?"
_ISO_TIME = re.compile(_ISO_CLOCK + _ISO_ZONE)
_ISO_DATETIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T" + _ISO_CLOCK + _ISO_ZONE)
_SEMVER = (
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-(?:(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)


def _email(value: str) -> bool:
    if len(value) > 254 or ".." in value:
        return False
    local = value.rsplit("@", 1)[0]
    return len(local) <= 64 and not local.startswith(".") and not local.endswith(".") and _EMAIL.fullmatch(value) is not None


def _url(value: str) -> bool:
    if any(ch.isspace() for ch in value) or len(value) > 2083:
        return False
    try:
        parsed = urlparse(value)
        return parsed.scheme in {"http", "https", "ftp", "ftps"} and bool(parsed.hostname) and (parsed.port is None or 0 < parsed.port < 65536)
    except ValueError:
        return False


def _iso_date(value: str) -> bool:
    # Python 3.11+ ``date.fromisoformat`` also accepts basic (YYYYMMDD) and week (YYYY-Www-D) dates; require YYYY-MM-DD.
    if _ISO_DATE.fullmatch(value) is None:
        return False
    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _iso_time(value: str) -> bool:
    if _ISO_TIME.fullmatch(value) is None:
        return False
    try:
        _dt.time.fromisoformat(value)
    except ValueError:
        return False
    return True


def _iso_datetime(value: str) -> bool:
    if _ISO_DATETIME.fullmatch(value) is None:
        return False
    try:
        _dt.datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _ipv4(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value)
    except ValueError:
        return False
    return True


def _ipv6(value: str) -> bool:
    try:
        ipaddress.IPv6Address(value)
    except ValueError:
        return False
    return True


def _latitude(value: str) -> bool:
    try:
        return -90.0 <= float(value) <= 90.0 and re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", value) is not None
    except ValueError:
        return False


def _longitude(value: str) -> bool:
    try:
        return -180.0 <= float(value) <= 180.0 and re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", value) is not None
    except ValueError:
        return False


def _coordinates(value: str) -> bool:
    parts = [p.strip() for p in value.split(",")]
    return len(parts) == 2 and _latitude(parts[0]) and _longitude(parts[1])


def _iban(value: str) -> bool:
    compact = value.replace(" ", "")
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    digits = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(digits) % 97 == 1


def populate(registry: PatternRegistry) -> None:
    """Register the built-in patterns. Called lazily by ``get_registry()``."""

    def add(name: str, regex: str | None = None, **kw: object) -> None:
        registry.register(name, regex, _builtin=True, **kw)  # type: ignore[arg-type]

    add("email", validator=_email, category="contact", description="Email address (syntax only)",
        examples=("alice@example.com", "first.last+tag@mail.example.org"), invalid_examples=("alice@", "a b@example.com", "a..b@example.com"),
        formats=("RFC 5322 dot-atom subset",), limitations="Syntax only: the mailbox or domain may not exist. Quoted local parts and internationalised addresses are not accepted.",
        normalizer=lambda s: s.strip().lower(), specificity=2, documentation="docs/data-quality/patterns.md")  # fmt: skip
    add("url", validator=_url, category="web", description="HTTP(S)/FTP URL with a host",
        examples=("https://example.com/a?b=1", "http://localhost:8080"), invalid_examples=("example.com", "https://", "http://a b.com"),
        limitations="Syntax only: the resource may not exist. Other schemes (mailto:, file:) are not accepted.", specificity=3)  # fmt: skip
    add("ipv4", validator=_ipv4, category="network", description="IPv4 address", examples=("192.168.0.1",), invalid_examples=("256.1.1.1", "1.2.3"),
        limitations="Format only; does not tell whether the address is routable.", specificity=3)  # fmt: skip
    add("ipv6", validator=_ipv6, category="network", description="IPv6 address", examples=("2001:db8::1",), invalid_examples=("12345::1",),
        limitations="Format only.", specificity=3)  # fmt: skip
    add("mac_address", r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}", category="network", description="MAC address (colon or hyphen separated)",
        examples=("00:1A:2B:3C:4D:5E",), invalid_examples=("00:1A:2B:3C:4D",), limitations="Format only; says nothing about the device or vendor.", specificity=2)  # fmt: skip
    add("uuid", r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", category="identifier",
        description="UUID in canonical 8-4-4-4-12 form", examples=("123e4567-e89b-12d3-a456-426614174000",), invalid_examples=("123e4567e89b12d3a456426614174000",),
        limitations="Format only: the UUID version/variant bits are not checked.", normalizer=lambda s: s.lower(), specificity=1)  # fmt: skip
    add("phone_e164", r"\+[1-9][0-9]{6,14}", category="contact", description="International phone number in E.164 form",
        examples=("+14155552671", "+442071838750"), invalid_examples=("14155552671", "+0123456789"), formats=("+<country><number>",),
        limitations="Format only: the number may be unassigned or inactive. Spaces and punctuation are not accepted.", specificity=2)  # fmt: skip
    add("phone_us", r"(?:\+1[ .-]?)?(?:\([2-9][0-9]{2}\)|[2-9][0-9]{2})[ .-]?[2-9][0-9]{2}[ .-]?[0-9]{4}", category="contact", locale="en-US",
        description="North American Numbering Plan phone number", examples=("(415) 555-2671", "415-555-2671", "+1 415 555 2671"),
        invalid_examples=("115-555-2671", "415-555-267", "(415 555-2671", "415) 555-2671"), limitations="Format only; does not check area-code assignment or activity.", specificity=3)  # fmt: skip
    add("postal_code_us", r"[0-9]{5}(?:-[0-9]{4})?", category="address", locale="en-US", description="US ZIP / ZIP+4 code",
        examples=("94105", "94105-1234"), invalid_examples=("9410", "94105-12"), limitations="Structure only; the ZIP code may not exist or be deliverable.", specificity=6)  # fmt: skip
    add("postal_code_uk", r"(?:GIR 0AA|[A-Z]{1,2}[0-9][A-Z0-9]? ?[0-9][A-Z]{2})", category="address", locale="en-GB",
        description="UK postcode", examples=("SW1A 1AA", "M11AE"), invalid_examples=("12345",), limitations="Structure only; does not check that the postcode exists.", specificity=4)  # fmt: skip
    add("postal_code_ca", r"[ABCEGHJ-NPRSTVXY][0-9][ABCEGHJ-NPRSTV-Z] ?[0-9][ABCEGHJ-NPRSTV-Z][0-9]", category="address", locale="en-CA",
        description="Canadian postal code", examples=("K1A 0B1", "M5V3L9"), invalid_examples=("D1A 0B1",), limitations="Structure only.", specificity=4)  # fmt: skip
    add("postal_code_in", r"[1-9][0-9]{5}", category="address", locale="en-IN", description="Indian PIN code (6 digits)",
        examples=("110001",), invalid_examples=("011000", "11000"), limitations="Structure only; any 6 digits not starting with 0 match.", specificity=7)  # fmt: skip
    add("postal_code_de", r"[0-9]{5}", category="address", locale="de-DE", description="German postal code (5 digits)",
        examples=("10115",), invalid_examples=("1011",), limitations="Structure only; indistinguishable from other 5-digit numbers.", specificity=8)  # fmt: skip
    add("date_iso", validator=_iso_date, category="datetime", description="Calendar date YYYY-MM-DD (ISO 8601)", examples=("2024-02-29",),
        invalid_examples=("2023-02-29", "29/02/2024", "20240229", "2024-W09-4"), formats=("YYYY-MM-DD",), limitations="Checks that the calendar date exists. No timezone semantics.", specificity=2)  # fmt: skip
    add("time_iso", validator=_iso_time, category="datetime", description="Time of day HH:MM[:SS[.ffffff]] (ISO 8601)", examples=("13:45", "13:45:10.250"),
        invalid_examples=("25:00", "1345", "T13:45", "24:00"), limitations="Does not validate timezone offsets semantically.", specificity=3)  # fmt: skip
    add("datetime_iso8601", validator=_iso_datetime, category="datetime", description="Date-time with 'T' separator (ISO 8601)",
        examples=("2024-05-01T12:30:00", "2024-05-01T12:30:00Z", "2024-05-01T12:30:00+05:30"), invalid_examples=("2024-05-01 12:30:00x", "2024-W09-4T12:00", "20240501T1230", "2024-05-01T12"),
        limitations="Extended format only (YYYY-MM-DDTHH:MM[:SS[.ffffff]][Z|+HH:MM]); basic, week and ordinal dates are not recognised.", specificity=2)  # fmt: skip
    add("integer", r"[-+]?[0-9]+", category="numeric", description="Integer written in decimal digits", examples=("42", "-7"), invalid_examples=("4.2", "1,000"),
        limitations="Leading zeros match; identifiers with leading zeros are not numbers.", specificity=9)  # fmt: skip
    add("decimal", r"[-+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", category="numeric", description="Decimal number (no exponent, no thousands separator)",
        examples=("3.14", "-0.5", "10"), invalid_examples=("1e5", "1,5"), limitations="Locale-specific separators are not accepted.", specificity=9)  # fmt: skip
    add("percentage", r"[-+]?[0-9]+(?:\.[0-9]+)?\s?%", category="numeric", description="Number followed by a percent sign", examples=("12.5%", "100 %"),
        invalid_examples=("12.5", "%"), limitations="Does not check that the value is a plausible percentage (e.g. 0-100).", specificity=4)  # fmt: skip
    add("currency_amount", r"[-+]?[$€£¥₹]?\s?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,4})?", category="finance",
        description="Monetary amount with optional symbol and thousands separators", examples=("$1,234.50", "99.99", "€10"), invalid_examples=("1,23", "12.", "USD 5"),
        limitations="Does not verify currency code or locale conventions (e.g. 1.234,50).", specificity=6)  # fmt: skip
    add("country_code_alpha2", r"[A-Z]{2}", validator=lambda s: s in ISO_3166_ALPHA2, category="locale", description="ISO 3166-1 alpha-2 country code",
        examples=("US", "IN", "DE"), invalid_examples=("UK", "us", "ZZ"), limitations="Snapshot of assigned codes; note 'UK' is not an ISO code (use GB). Codes can change over time.", specificity=4)  # fmt: skip
    add("currency_code", r"[A-Z]{3}", validator=lambda s: s in ISO_4217_CODES, category="finance", description="ISO 4217 currency code",
        examples=("USD", "EUR", "INR"), invalid_examples=("usd", "XXZ"), limitations="Snapshot of widely used active codes (funds and precious-metal codes excluded).", specificity=4)  # fmt: skip
    add("language_code", r"[a-z]{2}", validator=lambda s: s in ISO_639_1_CODES, category="locale", description="ISO 639-1 two-letter language code",
        examples=("en", "hi", "de"), invalid_examples=("EN", "xx"), limitations="Two-letter codes only; BCP 47 tags such as en-US are not accepted.", specificity=5)  # fmt: skip
    add("latitude", validator=_latitude, category="geo", description="Latitude in decimal degrees (-90..90)", examples=("37.7749", "-33.8688"),
        invalid_examples=("91", "abc"), limitations="Range check only; any number in range matches.", specificity=8)  # fmt: skip
    add("longitude", validator=_longitude, category="geo", description="Longitude in decimal degrees (-180..180)", examples=("-122.4194", "151.2093"),
        invalid_examples=("181", "x"), limitations="Range check only; any number in range matches.", specificity=8)  # fmt: skip
    add("coordinates", validator=_coordinates, category="geo", description="'latitude,longitude' pair in decimal degrees", examples=("37.7749,-122.4194", "37.7749, -122.4194"),
        invalid_examples=("91,0", "37.7"), limitations="Range check only; a valid pair need not be a real, populated place.", specificity=3)  # fmt: skip
    add("semantic_version", _SEMVER, category="software", description="Semantic Version 2.0.0", examples=("1.2.3", "1.0.0-rc.1+build.5"),
        invalid_examples=("1.2", "01.2.3"), documentation="https://semver.org", limitations="Syntax only; version ordering and release existence are not checked.", specificity=3)  # fmt: skip
    add("version_number", r"[vV]?[0-9]+(?:\.[0-9]+){1,3}", category="software", description="Dotted numeric version (2-4 parts)", examples=("1.2", "v2.10.3.4"),
        invalid_examples=("1", "1.a"), limitations="Does not cover pre-release or date-based versions.", specificity=6)  # fmt: skip
    add("file_extension", r"\.[A-Za-z0-9]{1,10}", category="file", description="File extension including the leading dot", examples=(".csv", ".tar"),
        invalid_examples=("csv", ".c-s"), limitations="Extension syntax only; says nothing about the file contents.", specificity=5)  # fmt: skip
    add("unit_of_measurement", r"[-+]?[0-9]+(?:\.[0-9]+)?\s?(?:mm|cm|km|m|in|ft|yd|mi|mg|kg|g|lb|oz|ml|l|ms|s|min|h|°C|°F|K|Pa|kPa|N|J|W|kW|V|A|Hz)",
        category="measurement", description="Number followed by a common SI/imperial unit", examples=("12.5 kg", "100m", "37°C"), invalid_examples=("12", "kg"),
        limitations="A short, fixed unit list; unit-dimension consistency is not checked.", specificity=5)  # fmt: skip
    add("boolean_text", r"(?i:true|false|yes|no|y|n)", category="logical", description="Boolean written as text", examples=("true", "No", "Y"), invalid_examples=("1", "maybe"),
        limitations="Digits 0/1 are intentionally excluded because they are ambiguous.", specificity=6)  # fmt: skip
    add("hex_color", r"#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})", category="web", description="CSS hex color", examples=("#fff", "#1A2B3C"), invalid_examples=("fff", "#ggg"), limitations="Syntax only; named colors and rgb() are not accepted.", specificity=3)  # fmt: skip
    add("iban", validator=_iban, category="finance", description="IBAN with mod-97 checksum", examples=("GB82 WEST 1234 5698 7654 32", "DE89370400440532013000"),
        invalid_examples=("GB82 WEST 1234 5698 7654 33",), limitations="Checksum and generic structure only; country-specific length is not enforced and the account may not exist.", specificity=2)  # fmt: skip
    add("slug", r"[a-z0-9]+(?:-[a-z0-9]+)*", category="web", description="URL slug (lowercase words separated by hyphens)", examples=("my-first-post",), invalid_examples=("My Post", "-a"), limitations="ASCII lowercase slugs only; Unicode slugs are not accepted.", specificity=7)  # fmt: skip
    convention = "No universal standard exists: this is a common convention (UPPERCASE prefix + digits). Register your own pattern for your organisation's real format."
    for name, desc in (
        ("customer_identifier", "Customer identifier"),
        ("order_identifier", "Order identifier"),
        ("invoice_identifier", "Invoice identifier"),
        ("employee_identifier", "Employee identifier"),
        ("product_sku", "Product SKU"),
    ):
        add(name, r"[A-Z]{2,6}[-_]?[0-9]{3,12}", category="business_identifier", description=f"{desc} (prefix + digits convention)",
            examples=("CUS-000123", "SKU12345"), invalid_examples=("12345", "cus-1"), limitations=convention, specificity=7)  # fmt: skip
