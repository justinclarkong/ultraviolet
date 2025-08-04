#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5} {105..200..5}; do
			printf '%s\n' "Scaling $f to ${i}%..."
			ffmpeg -i "$f" -vf "scale=ceil(iw*0.$i):ceil(ih*0.$i)" -c:a copy "${f%.*}_scaled-${i}%.mp4"
		done
	done
done
