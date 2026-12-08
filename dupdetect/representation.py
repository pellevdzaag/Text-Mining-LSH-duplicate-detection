# Product representation used as input for minhashing
# Each product becomes a set of tokens from the following:
# code: character 3-grams of product-code-like tokens found in the title,
# which are letters and numbers such as "UN46ES6580", separators are removed
# kv (stands for key-value): core attributes from the key-value pairs
# different keys that mean the same thing are mapped to one attribute
# w (stands for words): normalised title words, shop names are removed
# Only the title and the kv pairs are used, the modelID never is
# the MSMP baseline representation (title model words from the paper) is included 
# so I can compare against a baseline

import re

shop_noise = [
    "newegg.com", "best buy", "thenerds.net", "amazon.com", "lcd tvs",
]
# convert all different writing styles of XX inches and XXX herz to XXinch and XXXhz, idea from Hartveld et al. (2017)
inch = re.compile(r'(\d+(?:\.\d+)?)\s*(?:"|”|\'\'|-?\s*inch(?:es)?\b)', re.I)
hz = re.compile(r"(\d+)\s*-?\s*hz\b", re.I)

def clean_text(text):
    # Normalise the title text, remove shop names and set to lowercases
    t = text.lower()
    t = inch.sub(r"\1inch ", t)
    t = hz.sub(r"\1hz", t)
    for noise in shop_noise:
        t = t.replace(noise, " ")
    return re.sub(r"\s+", " ", t).strip()

unit_suffix = re.compile(r"^\d+(?:\.\d+)?(hz|inch|p|i|k|w|mm|cm|lbs?)$")
def product_codes(title):
    # Title tokens that look like product codes, more than 5 chars, letters and digits
    codes = set()
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/\.]*", title):
        compact = re.sub(r"[\-/\.]", "", tok).lower()
        if len(compact) < 5:
            continue
        if not (re.search(r"\d", compact) and re.search(r"[a-z]", compact)):
            continue
        if unit_suffix.match(compact):      # 120hz, 1080p, 46inch, ...
            continue
        codes.add(compact)
    return codes

def char_qgrams(s, q=3):
    return {s[i:i + q] for i in range(len(s) - q + 1)} if len(s) >= q else {s}

def code_tokens(product, q=3):
    grams = set()
    for code in product_codes(product.title):
        grams |= char_qgrams(code, q)
    return {"code:" + g for g in grams}

def _first_number(text):
    m = re.search(r"\d+(?:\.\d+)?", text)
    return float(m.group()) if m else None

def _size_inches(text):
    # Extract size in inches
    m = re.search(r"(\d+)(?:-(\d+)/(\d+))?", text)
    if not m:
        return None
    size = float(m.group(1))
    if m.group(2):
        size += float(m.group(2)) / float(m.group(3))
    return size

def _vertical_resolution(text):
    # Convert resolution to a vast number
    t = text.lower()
    if "2160" in t or "4k" in t:
        return 2160
    if "1080" in t:
        return 1080
    if "720" in t or "768" in t:
        return 720
    m = re.search(r"\d+\s*x\s*(\d+)", t)
    return int(m.group(1)) if m else None

def build_brand_vocabulary(products):
    # Brands that are used in the kv pairs
    brands = set()
    for p in products:
        for k, v in p.features.items():
            if "brand" in k.lower() and v.strip():
                brands.add(v.strip().lower().split()[0])
    return brands

def kv_tokens(product, brand_vocab):
    out = set()
    brand = None
    for k, v in product.features.items():
        key = k.lower().rstrip(":").strip()
        if "brand" in key and v.strip():
            brand = v.strip().lower().split()[0]
        elif "size" in key and ("screen" in key or "display" in key or "diagonal" in key):
            s = _size_inches(v)
            if s:
                out.add(f"kv:size={round(s)}")
        elif key in ("maximum resolution", "vertical resolution", "native resolution", "resolution"):
            r = _vertical_resolution(v)
            if r:
                out.add(f"kv:res={r}")
        elif key in ("screen refresh rate", "refresh rate", "standard refresh rate"):
            n = _first_number(v)
            if n:
                out.add(f"kv:hz={int(n)}")
    if brand is None: # Look the brand up in the title
        for word in clean_text(product.title).split():
            if word in brand_vocab:
                brand = word
                break
    if brand:
        out.add("kv:brand=" + brand)
    return out

def title_word_tokens(product):
    return {"w:" + w for w in re.findall(r"[a-z0-9][a-z0-9\.]*", clean_text(product.title))}

def proposed_representation(products, components=("code", "kv", "w")):
    # Token set per product for the method
    brand_vocab = build_brand_vocabulary(products)
    sets = []
    for p in products:
        s = set()
        if "code" in components:
            s |= code_tokens(p)
        if "kv" in components:
            s |= kv_tokens(p, brand_vocab)
        if "w" in components:
            s |= title_word_tokens(p)
        sets.append(s)
    return sets

model_word = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
def msmp_representation(products):
    """Baseline: model words from the title only (van Dam et al., 2016)."""
    return [{m.group(0) for m in model_word.finditer(p.title)} for p in products]
