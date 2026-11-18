"""Assemble the static parts of iph.so/exhaust into a site checkout.

  python3 build_site.py SITE_DIR      (e.g. ~/Projects/site-exhaust)

Writes SITE_DIR/public/exhaust/{site.css, validation.html, vendor/d3.v7.9.0.min.js, data/scorecard/*.json}.
validation.html is the 17 Nov 2026 baseline scorecard (scorecard_body.html, originally a Dashboard page)
on a tiny `dash` shim that reads the baseline datasets from data/scorecard/. index.html is hand-written
(index.html here) and copied as is. Every number on these pages comes from FACTS.md."""
import json, os, re, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.expanduser(sys.argv[1])
OUT = os.path.join(SITE, "public", "exhaust")
DATA = os.path.expanduser("~/Projects/stonelab-runs/exhaust-scorecard/sc1116/datasets_baseline")
os.makedirs(os.path.join(OUT, "data", "scorecard"), exist_ok=True)
os.makedirs(os.path.join(OUT, "vendor"), exist_ok=True)
shutil.copy(os.path.join(HERE, "site.css"), OUT)
shutil.copy(os.path.join(HERE, "d3.v7.9.0.min.js"), os.path.join(OUT, "vendor"))
shutil.copy(os.path.join(HERE, "D3_LICENSE"), os.path.join(OUT, "vendor"))
names = []
for f in sorted(os.listdir(DATA)):
    if not f.endswith(".json"): continue
    d = json.load(open(os.path.join(DATA, f)))
    if f == "status.json":  # the two ARC rows, worded to match FACTS.md and the explainer
        for r in d["rows"]:
            if r["order"] == 6: r["summary"] = "Coupled plasma and 2-D gas run on V3A (single-temperature, atoms only): divertor pressure inferred from target flux 34 Pa, against CFS's 21 Pa; the tubes nearest the separatrix stay attached and the outer ones detach. Argon thresholds wait for a rerun on the audited model."
            if r["order"] == 7: r["summary"] = "The pumps remove 4e18 D/s against the ~1e23 D/s CFS's design needs, and the chamber gas sits near 1e17 m^-3: the model misses the measured link between target flux and divertor pressure. Coupled runs with D2 molecules do not converge yet."
    # rows only: the meta blocks carry the builder's source code and local paths
    json.dump({"rows": d["rows"]}, open(os.path.join(OUT, "data", "scorecard", f), "w"), separators=(",", ":"))
    names.append(f[:-5])

CUR = ' aria-current="page"'
NAV = lambda cur: "".join(f'<a href="{h}"{CUR if k == cur else ""}>{t}</a>' for k, h, t in [
    ("index", "./", "How it works"), ("sim", "sim/", "Simulator"), ("3d", "3d/", "3-D view"), ("validation", "validation.html", "Validation")])
HEAD = lambda title: f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex">
<title>{title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@600;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<link rel="stylesheet" href="site.css">
"""

# ---- validation.html
body = open(os.path.join(HERE, "scorecard_body.html")).read()
body = body.split("\n", 1)[1] if body.startswith("<meta") else body
body = body.replace("<h1>Exhaust model scorecard</h1>", "<h1>How well the model works</h1>")
body = re.sub(r'<details>\s*<summary>How these were run</summary>.*?</details>', """<details>
    <summary>How these were run</summary>
    <p class="muted">Every model run uses the same code (the 17 November 2026 baseline) and the same inputs as the reference it is compared with. "Ours" is the two-temperature model with a kinetic sheath and 30 % of the scrape-off-layer power in the ions; the single-temperature rows switch the ion energy equation off and change nothing else. The Hermes-3 comparisons ran two-temperature on both sides, with Hermes-3 runs from 11 to 15 November 2026. The experimental data are the public TCV-X21 dataset, the MAST-U shaping data of Verhaegh et al. (2025) and the AUG #39520 detachment-onset analysis.</p>
  </details>""", body, flags=re.S)
SHIM = """<script>
// Minimal stand-in for the dashboard runtime the scorecard was written for: draw functions are
// registered by name and run once the datasets (data/scorecard/*.json) have loaded.
window.dash = (() => {
  const draws = {}, data = {}, calcs = [];
  let ready = false;
  const run = (name) => document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => { try { draws[name](el); } catch (e) { console.error(name, e); } });
  return {
    colors: ['#ff9e5e', '#8fb3ff', '#5ef2c7', '#d7a6ff', '#ffcf6e'],
    draw(name, fn) { if (fn) draws[name] = fn; if (ready && draws[name]) run(name); },
    data(name) { return name in data ? { status: 'ok', data: data[name] } : { status: ready ? 'error' : 'loading', data: null }; },
    calc(name, o) { calcs.push([name, o]); },
    async load(names) {
      await Promise.all(names.map(async (n) => { try { const r = await fetch(`data/scorecard/${n}.json`); data[n] = (await r.json()).rows; } catch (e) { console.error(n, e); } }));
      for (const [name, o] of calcs) { try { data[name] = o.fn(...o.inputs.map((i) => data[i])); } catch (e) { console.error(name, e); } }
      ready = true;
      Object.keys(draws).forEach(run);
      // once more after layout and web fonts settle (charts size themselves from their box)
      document.fonts?.ready.then(() => requestAnimationFrame(() => Object.keys(draws).forEach(run)));
      setTimeout(() => Object.keys(draws).forEach(run), 400);
      let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() => Object.keys(draws).forEach(run), 150); });
    },
  };
})();
</script>"""
page = HEAD("Exhaust Model Validation") + f"""<script src="vendor/d3.v7.9.0.min.js"></script>
{SHIM}
<style>.sc {{ max-width: 1080px; }} .sc h1 {{ font-weight: 800; }} .sc-tip {{ position: absolute; pointer-events: none; background: var(--cds-surface-popover); box-shadow: var(--cds-shadow-popover); border: 1px solid var(--rule); border-radius: 6px; padding: 4px 8px; font: 12px var(--mono); }} details summary {{ cursor: pointer; color: var(--muted); }} #status-table td, #status-table th {{ white-space: normal; text-align: left; vertical-align: top; }} #status-table td:last-child {{ min-width: 32ch; color: var(--muted); }} .sc-verdict {{ white-space: nowrap; }}</style>
</head>
<body>
<header class="site"><div class="in"><b>ARC exhaust</b><nav>{NAV("validation")}</nav></div></header>
<main class="page">
{body}
</main>
<script>dash.load({json.dumps(names)});</script>
</body>
</html>
"""
open(os.path.join(OUT, "validation.html"), "w").write(page)

# ---- index.html (hand-written)
src = os.path.join(HERE, "index.html")  # rendered from index.tmpl.html + physics_map.py
if os.path.exists(src):
    html = open(src).read().replace("{{NAV}}", NAV("index"))
    open(os.path.join(OUT, "index.html"), "w").write(html)
print("wrote", OUT, "datasets:", names)
