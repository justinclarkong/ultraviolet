#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5} {105..200..5}; do
			printf '%s\n' "Scaling $f to ${i}%..."
			magick "$f" -scale "$i"% "${f%.*}_scaled-${i}%.png"
		done
	done
done
