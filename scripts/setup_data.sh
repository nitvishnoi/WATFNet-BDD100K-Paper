#!/usr/bin/env bash
# Lays out BDD100K (and optionally DAWN) the way the code expects. Download the archives yourself
# from https://bdd-data.berkeley.edu (BDD100K license applies): bdd100k_images_100k.zip,
# bdd100k_labels.zip (per-image JSON labels, "100k/{train,val}/*.json") and
# bdd100k_drivable_maps.zip. Then:
#
#   BDD100K_ZIP_DIR=~/Downloads bash scripts/setup_data.sh
#
# Resulting layout:
#   data/bdd100k/images_100k/100k/{train,val}/*.jpg
#   data/bdd100k/labels/100k/{train,val}/*.json
#   data/bdd100k/drivable_maps/labels/{train,val}/*_drivable_id.png
#   data/dawn/{Fog,Rain,Sand,Snow}/...        (optional, training only)
set -euo pipefail
cd "$(dirname "$0")/.."
Z=${BDD100K_ZIP_DIR:-$HOME/Downloads}
D=data/bdd100k
mkdir -p $D/images_100k $D/labels $D/drivable_maps
unzip -q -n "$Z/bdd100k_images_100k.zip" -d $D/images_100k
unzip -q -n "$Z/bdd100k_labels.zip" -d $D/labels
unzip -q -n "$Z/bdd100k_drivable_maps.zip" -d $D/drivable_maps_tmp
# the drivable-map archive nests its folders; keep only labels/{train,val}
src=$(find $D/drivable_maps_tmp -type d -name labels | head -1)
mv "$src" $D/drivable_maps/labels && rm -rf $D/drivable_maps_tmp
for s in train val; do
  printf "%-5s images %6d  labels %6d  drivable maps %6d\n" $s \
    "$(find $D/images_100k/100k/$s -name '*.jpg' | wc -l)" "$(find $D/labels/100k/$s -name '*.json' | wc -l)" \
    "$(find $D/drivable_maps/labels/$s -name '*_drivable_id.png' | wc -l)"
done
