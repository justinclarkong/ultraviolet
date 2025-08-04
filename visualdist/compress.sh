#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5}; do
			printf '%s\n' "Compressing $f to ${i}%..."
			magick "$f" -quality "$i"% "${f%.*}_compressed-${i}%.jpg"
		done
	done
done
