#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5} {105..200..5}; do
			printf '%s\n' "Scaling $f to ${i}%..."
			d=$(awk "BEGIN { print $i / 100 }")
			# (n+1) & -2 to round up to an even number, as odd dimensions are not allowed
			ffmpeg -y -i "$f" -vf "scale=-2:bitand(ih*$d+1\,-2)"  -c:a copy "${f%.*}_scaled-${i}%.mp4"
		done
	done
done
