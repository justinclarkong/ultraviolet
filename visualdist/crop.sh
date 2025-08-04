#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5}; do
			printf '%s\n' "Cropping $f to ${i}%..."
			magick "$f" -gravity Center -crop "$i"% "${f%.*}_cropped-${i}%.png"
		done
	done
done
