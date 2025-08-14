#!/usr/bin/env bash
cd "${0%%/*}" || exit
for i in ../input/videos/*; do
	./vid_crop.sh "$i"
	./vid_filter.sh "$i"
	./vid_scale.sh "$i"
	./vid_compress.sh "$i"
done
