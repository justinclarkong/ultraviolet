#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5}; do
			printf '%s\n' "Blurring $f to ${i}%..."
			magick "$f" -blur 0x0."$i" "${f%.*}_blurred-${i}%.png"
		done
	done
done
