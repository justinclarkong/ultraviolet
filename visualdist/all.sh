#!/usr/bin/env bash
for i in ../input/images/{real,invisible-watermark,stable_diffusion,stable_signature,synthid}; do
	./crop.sh "$i"
	./filter.sh "$i"
	./scale.sh "$i"
	./compress.sh "$i"
done
