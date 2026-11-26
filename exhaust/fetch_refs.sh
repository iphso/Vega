#!/bin/sh
# Re-fetch the public inputs for exhaust/ (gitignored): CFS's ARC exhaust analysis
# (Eich & Body 2026, JPP 92 E66; code MIT per its LICENSE) and the ARC V3A digital assets (CC-BY).
set -e
cd "$(dirname "$0")"
mkdir -p refs/arc_v3a cfs
for f in device_V3A.json geqdsk-ARCv3a input.gacode_V3A ARC_V3A_kinetic_tokamaker_800res.eqdsk p100000.00001_V3A_800res; do
  [ -f "refs/arc_v3a/$f" ] || curl -sL -o "refs/arc_v3a/$f" "https://zenodo.org/records/19498373/files/$f"
done
if [ ! -f cfs/main.py ]; then
  curl -sL -o /tmp/arc_exhaust_analysis.zip "https://zenodo.org/records/18869845/files/analysis_for_ARC_divertor_physics_basis.zip"
  unzip -q -o /tmp/arc_exhaust_analysis.zip -d /tmp/arc_exhaust_analysis
  cp -r /tmp/arc_exhaust_analysis/analysis_for_ARC_divertor_physics_basis/. cfs/
fi
[ -f refs/eich_arc_exhaust.pdf ] || curl -sL -o refs/eich_arc_exhaust.pdf "https://www.cambridge.org/core/services/aop-cambridge-core/content/view/EE21BB8586540AACDA3B624D9058EFF3"
# SPARC public inputs (MIT): PRD/XPT freegs equilibria, EQlibrary, approximate IMAS wall. Not the V2y PFCs Lore 2024 used.
[ -d refs/sparc_public/repo ] || git clone -q --depth 1 https://github.com/cfs-energy/SPARCPublic.git refs/sparc_public/repo
