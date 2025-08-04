#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5}; do
			printf '%s\n' "Filtering $f to ${i}%..."
			ffmpeg -i "$f" -vf "gblur=sigma=0.$i" -c:a copy "${f%.*}_filtered-${i}%.mp4"
		done
	done
done
