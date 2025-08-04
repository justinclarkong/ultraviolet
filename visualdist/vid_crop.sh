#!/usr/bin/env bash
for d; do
	for f in "$d"/*; do
		[[ $f == *_*-[0-9]*%* ]] && continue
		for i in {05..95..5}; do
			printf '%s\n' "Cropping $f to ${i}%..."
			ffmpeg -i "$f" -vf "crop=in_w*0.$i:in_h*0.$i:(in_w-in_w*0.$i)/2:(in_h-in_h*$i)/2" -c:a copy "${f%.*}_cropped-${i}%.mp4"
		done
	done
done
