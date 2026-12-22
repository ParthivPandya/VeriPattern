# Semantic patterns

A semantic pattern says a value *looks like* an email, UUID, postal code... It never claims the thing exists (an email may be well-formed and still undeliverable). Every built-in documents its limitations: `vp.get_pattern("email").describe()`.

```python
vp.list_patterns(category="locale")
vp.search_patterns("postal code")
vp.get_pattern("iban").limitations
vp.validate("a@example.com", semantic_type="email")        # or pattern="email"
```

## Built-in patterns (39)

| Category | Names |
|---|---|
| contact | `email`, `phone_e164`, `phone_us` |
| web / network | `url`, `slug`, `hex_color`, `ipv4`, `ipv6`, `mac_address` |
| identifier | `uuid` |
| address | `postal_code_us`, `postal_code_uk`, `postal_code_ca`, `postal_code_in`, `postal_code_de` |
| datetime | `date_iso`, `time_iso`, `datetime_iso8601` |
| numeric | `integer`, `decimal`, `percentage` |
| finance | `currency_amount`, `currency_code` (ISO 4217 snapshot), `iban` (mod-97) |
| locale | `country_code_alpha2` (ISO 3166-1 snapshot), `language_code` (ISO 639-1) |
| geo | `latitude`, `longitude`, `coordinates` |
| software / file / measurement / logic | `semantic_version`, `version_number`, `file_extension`, `unit_of_measurement`, `boolean_text` |
| business_identifier (conventions) | `customer_identifier`, `order_identifier`, `invoice_identifier`, `employee_identifier`, `product_sku` |

The *business identifier* patterns are only a "prefix + digits" convention (no universal standard exists); register your organisation's real format instead. The name `customer_id` is intentionally **not** built in, so `vp.register_pattern("customer_id", ...)` works.
Code lists are snapshots (for instance `UK` is not an ISO country code; the code is `GB`) and can age.

## Custom patterns

```python
vp.register_pattern("customer_id", r"CUS-[0-9]{6}", description="Customer identifier", examples=["CUS-000001"])
vp.register_pattern("even", r"[0-9]+", validator=lambda s: int(s) % 2 == 0, normalizer=lambda s: s.lstrip("0") or "0")
vp.register_pattern("id", r"[0-9]+", namespace="acme")            # full name: acme.id
```

* Names are lowercase `[a-z][a-z0-9_]*`; a namespace avoids clashes (`acme.id` vs `globex.id`; a bare ambiguous name raises).
* Registration checks `examples` (must match) and `invalid_examples` (must not).
* `on_conflict="error"` (default), `"skip"` or `"replace"`. **Built-ins are never replaced silently**: replacing one needs `on_conflict="replace", allow_builtin_override=True`.
* Metadata: description, category, examples, formats, locale, limitations, normalizer, version, documentation.
* `registry.detect(values)` ranks semantic types by coverage and returns several when a format is genuinely ambiguous (digits are an `integer` *and* maybe a postal code). The `business_identifier` conventions are excluded from detection.
* A failing custom validator means "no match", never a crash.

## Plugins

`registry.load_plugins()` loads entry points in the group `veripattern.patterns`; each must be a callable `register(registry)`. Plugins are never loaded implicitly.

```toml
[project.entry-points."veripattern.patterns"]
acme = "acme_patterns:register"
```
