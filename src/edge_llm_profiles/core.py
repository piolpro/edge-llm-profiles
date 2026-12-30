import math

PROFILES = [
    {"id":"small-3b-q4", "family":"3B class", "params_billion":3, "quantization":"q4_k_m", "bits":4.8, "layers":28, "kv_heads":4, "head_dim":128, "use":"fast drafting, low-memory assistants"},
    {"id":"medium-8b-q4", "family":"8B class", "params_billion":8, "quantization":"q4_k_m", "bits":4.8, "layers":32, "kv_heads":8, "head_dim":128, "use":"general local coding/chat"},
    {"id":"medium-8b-q8", "family":"8B class", "params_billion":8, "quantization":"q8", "bits":8.5, "layers":32, "kv_heads":8, "head_dim":128, "use":"higher quality general local chat"},
    {"id":"large-14b-q4", "family":"14B class", "params_billion":14, "quantization":"q4_k_m", "bits":4.8, "layers":40, "kv_heads":8, "head_dim":128, "use":"stronger reasoning on high-memory consumer GPUs"},
    {"id":"large-32b-q4", "family":"32B class", "params_billion":32, "quantization":"q4_k_m", "bits":4.8, "layers":64, "kv_heads":8, "head_dim":128, "use":"high-quality local inference on 24GB+ GPUs"},
]
GIB = 1024 ** 3


def weight_gib(params_billion, bits):
    return params_billion * 1e9 * bits / 8 / GIB


def kv_gib(profile, context):
    return profile["layers"] * profile["kv_heads"] * profile["head_dim"] * 2 * context * 2 / GIB


def memory_requirement(profile, context):
    weights = weight_gib(profile["params_billion"], profile["bits"])
    kv = kv_gib(profile, context)
    overhead = 1.0
    return {"weights_gib": weights, "kv_gib": kv, "overhead_gib": overhead, "total_gib": weights + kv + overhead}


def score_profile(profile, vram_gib, ram_gib=None, context=8192):
    requirement = memory_requirement(profile, context)
    total = requirement["total_gib"]
    fits_vram = total <= vram_gib
    fits_ram = ram_gib is None or total <= ram_gib
    headroom = vram_gib - total
    quality = math.log(profile["params_billion"] + 1, 2) * 10
    quant_penalty = max(0, 8 - profile["bits"]) * 0.5
    score = quality - quant_penalty + min(headroom, 8)
    if not fits_vram or not fits_ram:
        score -= 100 + abs(min(headroom, 0)) * 10
    return {"profile": profile, "requirement": requirement, "fits_vram": fits_vram, "fits_ram": fits_ram, "headroom_gib": headroom, "score": score, "rationale": "{} at {} with {:.1f} bits needs about {:.1f} GiB including KV cache at {} context".format(profile["family"], profile["quantization"], profile["bits"], total, context)}


def recommend(vram_gib, ram_gib=None, context=8192, profiles=None):
    if not math.isfinite(vram_gib) or vram_gib < 0:
        raise ValueError('VRAM must be finite and non-negative')
    if ram_gib is not None and (not math.isfinite(ram_gib) or ram_gib <= 0):
        raise ValueError('RAM must be finite and positive')
    if context <= 0:
        raise ValueError('context must be positive')
    rows = [score_profile(profile, vram_gib, ram_gib, context) for profile in (profiles or PROFILES)]
    rows.sort(key=lambda x: -x["score"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def markdown_table(rows):
    lines = ["| Rank | Profile | Memory GiB | Headroom GiB | Fits VRAM | Use | Rationale |", "| ---: | --- | ---: | ---: | --- | --- | --- |"]
    for row in rows:
        profile = row["profile"]
        lines.append("| {} | {} | {:.1f} | {:.1f} | {} | {} | {} |".format(row["rank"], profile["id"], row["requirement"]["total_gib"], row["headroom_gib"], "yes" if row["fits_vram"] else "no", profile["use"], row["rationale"]))
    return "\n".join(lines)
